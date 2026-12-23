/*! Average-Strategy EV, Opponent CFV, and Street Posterior Collection for Flop Solver */

use super::super::exact_cfr::{
    ExactTreeArena, MAX_EXACT_BUCKETS, OppCfvEvalCtx, eval_decision_opp_cfv_avg,
    eval_exact_decision_avg, eval_fold_avg, eval_fold_opp_cfv, eval_showdown_avg,
    eval_showdown_opp_cfv, eval_turn_leaf_opp_cfv,
};
use super::super::exact_common::{
    StreetPosteriorSpec, StreetPosteriorWalkCfg, StreetPosteriorWalkCursor, StreetTransitionMeta,
    collect_street_decision_transitions, collect_street_posterior_with_walker,
    eval_chance_branches_avg, push_transition_street_posterior,
};
use super::super::reach::{SolvedStreetPosterior, StreetActionPosterior};
use super::super::solver::SubgameIterContext;
use super::{FLOP_BOARD_CARDS, FlopNode, FlopRanges};
use crate::game::{config::ROUND_FLOP, holdem::Card};

pub(super) fn eval_flop_exact_avg(
    nodes: &[FlopNode],
    arena: &ExactTreeArena,
    ranges: &FlopRanges,
    node_idx: usize,
    opp_reach: &[f64],
    my_player: usize,
    has_opp_lock: bool,
) -> f64 {
    match &nodes[node_idx] {
        FlopNode::Fold { turn_idx, payoffs } => {
            let compat = match turn_idx {
                Some(ti) => &ranges.turns[*ti].compat_mat,
                None => &ranges.allin_compat_mat,
            };
            eval_fold_avg(opp_reach, compat, payoffs[my_player])
        }
        FlopNode::AllInShowdown {
            turn_idx,
            p0_contrib,
            p1_contrib,
        } => {
            let (win_mat, lose_mat) = match turn_idx {
                Some(ti) => (&ranges.turns[*ti].win_mat, &ranges.turns[*ti].lose_mat),
                None => (&ranges.allin_win_mat, &ranges.allin_lose_mat),
            };
            eval_showdown_avg(
                opp_reach,
                win_mat,
                lose_mat,
                (*p0_contrib, *p1_contrib),
                my_player,
            )
        }
        FlopNode::TurnLeaf { payoff_p0_mat, .. } => {
            let sign = if my_player == 0 { 1.0 } else { -1.0 };
            let mut ev = 0.0f64;
            for (o, &ow) in opp_reach.iter().enumerate() {
                ev += ow * (payoff_p0_mat[o] as f64);
            }
            sign * ev
        }
        FlopNode::ChanceTurn {
            branch_offset,
            branch_len,
            ..
        } => eval_chance_branches_avg(arena, *branch_offset, *branch_len, |child_idx| {
            eval_flop_exact_avg(
                nodes,
                arena,
                ranges,
                child_idx,
                opp_reach,
                my_player,
                has_opp_lock,
            )
        }),
        FlopNode::Decision { turn_idx, data } => {
            let opp_bases = match turn_idx {
                Some(ti) => ranges.turns[*ti].opp_base.as_slice(),
                None => ranges.opp_bases.as_slice(),
            };
            eval_exact_decision_avg(
                data,
                arena,
                opp_bases,
                opp_reach,
                my_player,
                has_opp_lock,
                |child_idx, next_opp| {
                    eval_flop_exact_avg(
                        nodes,
                        arena,
                        ranges,
                        child_idx,
                        next_opp,
                        my_player,
                        has_opp_lock,
                    )
                },
            )
        }
    }
}

fn eval_flop_opp_cfv_vec(
    nodes: &[FlopNode],
    ranges: &FlopRanges,
    node_idx: usize,
    hero_reach: &[f64],
    ctx: &OppCfvEvalCtx<'_>,
    out: &mut [f64; MAX_EXACT_BUCKETS],
) {
    let o_len = ranges.opp_buckets.len();
    let opp_player = 1 - ctx.my_player;
    match &nodes[node_idx] {
        FlopNode::Fold { turn_idx, payoffs } => {
            let compat = match turn_idx {
                Some(ti) => &ranges.turns[*ti].compat_mat,
                None => &ranges.allin_compat_mat,
            };
            eval_fold_opp_cfv(hero_reach, compat, o_len, payoffs[opp_player], out);
        }
        FlopNode::AllInShowdown {
            turn_idx,
            p0_contrib,
            p1_contrib,
        } => {
            let (win_mat, lose_mat) = match turn_idx {
                Some(ti) => (&ranges.turns[*ti].win_mat, &ranges.turns[*ti].lose_mat),
                None => (&ranges.allin_win_mat, &ranges.allin_lose_mat),
            };
            eval_showdown_opp_cfv(
                hero_reach,
                win_mat,
                lose_mat,
                o_len,
                (*p0_contrib, *p1_contrib),
                opp_player,
                out,
            );
        }
        FlopNode::TurnLeaf { payoff_p0_mat, .. } => {
            eval_turn_leaf_opp_cfv(hero_reach, payoff_p0_mat, o_len, opp_player, out);
        }
        FlopNode::ChanceTurn {
            branch_offset,
            branch_len,
            ..
        } => {
            out[..o_len].fill(0.0);
            let mut child_ev = [0.0f64; MAX_EXACT_BUCKETS];
            for &(child_idx, prob) in
                &ctx.arena.chance_branches[*branch_offset..*branch_offset + *branch_len]
            {
                eval_flop_opp_cfv_vec(nodes, ranges, child_idx, hero_reach, ctx, &mut child_ev);
                for o in 0..o_len {
                    out[o] += prob * child_ev[o];
                }
            }
        }
        FlopNode::Decision { turn_idx, data } => {
            let opp_bases = match turn_idx {
                Some(ti) => ranges.turns[*ti].opp_base.as_slice(),
                None => ranges.opp_bases.as_slice(),
            };
            let sub_ctx = OppCfvEvalCtx {
                arena: ctx.arena,
                opp_bases,
                o_len,
                my_player: ctx.my_player,
                has_opp_lock: ctx.has_opp_lock,
            };
            eval_decision_opp_cfv_avg(
                data,
                &sub_ctx,
                hero_reach,
                out,
                |child_idx, next_hero, buf| {
                    eval_flop_opp_cfv_vec(nodes, ranges, child_idx, next_hero, ctx, buf);
                },
            );
        }
    }
}

fn collect_flop_paths_rec(
    nodes: &[FlopNode],
    walk_cfg: &StreetPosteriorWalkCfg<'_>,
    ranges: &FlopRanges,
    stack_size: i32,
    node_idx: usize,
    cursor: &StreetPosteriorWalkCursor<'_>,
    out_paths: &mut Vec<StreetActionPosterior>,
) {
    let trans_pot = match &nodes[node_idx] {
        FlopNode::AllInShowdown {
            p0_contrib,
            p1_contrib,
            ..
        } => Some((p0_contrib + p1_contrib).round() as i32),
        FlopNode::TurnLeaf { pot, .. } | FlopNode::ChanceTurn { pot, .. } => Some(*pot),
        _ => None,
    };
    if let Some(transition_pot) = trans_pot {
        let meta = StreetTransitionMeta {
            hero_reach_init: &ranges.hero_reach_init,
            o_len: ranges.opp_buckets.len(),
            transition_pot,
            stack_size,
        };
        push_transition_street_posterior(
            walk_cfg,
            &meta,
            cursor,
            out_paths,
            |h_cond, eval_ctx, buf| {
                eval_flop_opp_cfv_vec(nodes, ranges, node_idx, h_cond, eval_ctx, buf);
            },
        );
        return;
    }
    if let FlopNode::Decision {
        turn_idx: None,
        data,
    } = &nodes[node_idx]
    {
        collect_street_decision_transitions(
            walk_cfg,
            data,
            cursor,
            |child_idx, next_suffix, next_len, next_hero, next_opp| {
                let next_cursor = StreetPosteriorWalkCursor {
                    cur_suffix: next_suffix,
                    cur_len: next_len,
                    hero_mults: next_hero,
                    opp_mults: next_opp,
                };
                collect_flop_paths_rec(
                    nodes,
                    walk_cfg,
                    ranges,
                    stack_size,
                    child_idx,
                    &next_cursor,
                    out_paths,
                );
            },
        );
    }
}

pub(super) fn collect_flop_street_posterior(
    nodes: &[FlopNode],
    arena: &ExactTreeArena,
    ranges: &FlopRanges,
    iter_ctx: &SubgameIterContext<'_>,
    board_3: [Card; FLOP_BOARD_CARDS],
    has_opp_lock: bool,
) -> Option<SolvedStreetPosterior> {
    let hero_dist = iter_ctx.hero_reach_opt?;
    let root_actions_len = iter_ctx.hist_rounds[(ROUND_FLOP - 1) as usize].len();
    let spec = StreetPosteriorSpec {
        round: ROUND_FLOP,
        my_player: iter_ctx.my_player,
        board: &board_3,
        root_actions_len,
        hero_buckets: &ranges.hero_buckets,
        opp_buckets: &ranges.opp_buckets,
        hero_dist,
        opp_dist: iter_ctx.reach_dist,
    };
    collect_street_posterior_with_walker(
        &spec,
        arena,
        &ranges.opp_bases,
        has_opp_lock,
        |walk_cfg, cursor, out_paths| {
            collect_flop_paths_rec(
                nodes,
                walk_cfg,
                ranges,
                iter_ctx.stack_size,
                0,
                cursor,
                out_paths,
            );
        },
    )
}
