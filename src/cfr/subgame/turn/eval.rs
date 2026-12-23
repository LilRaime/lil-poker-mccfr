/*! Average-Strategy EV, Opponent CFV, Street Posterior, and Leaf-Sample Extraction for Turn Solver */

use super::super::exact_cfr::{
    ExactTreeArena, MAX_EXACT_BUCKETS, OppCfvEvalCtx, eval_decision_opp_cfv_avg,
    eval_decision_pairwise_p0_ev_mat, eval_exact_decision_avg, eval_fold_avg, eval_fold_opp_cfv,
    eval_showdown_avg, eval_showdown_opp_cfv, run_exact_cfr_driver,
};
use super::super::exact_common::{
    StreetPosteriorSpec, StreetPosteriorWalkCfg, StreetPosteriorWalkCursor, StreetTransitionMeta,
    build_exact_root_game, collect_street_decision_transitions,
    collect_street_posterior_with_walker, eval_chance_branches_avg,
    push_transition_street_posterior,
};
use super::super::reach::{SolvedStreetPosterior, StreetActionPosterior};
use super::super::solver::SubgameIterContext;
use super::{
    TURN_BOARD_CARDS, TurnNode, TurnRanges, TurnTreeCfg, build_turn_node, build_turn_ranges,
    traverse_turn_cfr,
};
use crate::game::{config::ROUND_TURN, holdem::Card};

pub(super) fn eval_turn_exact_avg(
    nodes: &[TurnNode],
    arena: &ExactTreeArena,
    ranges: &TurnRanges,
    node_idx: usize,
    opp_reach: &[f64],
    my_player: usize,
    has_opp_lock: bool,
) -> f64 {
    match &nodes[node_idx] {
        TurnNode::Fold { river_idx, payoffs } => {
            let compat = match river_idx {
                Some(r_idx) => &ranges.rivers[*r_idx].compat_mat,
                None => &ranges.allin_compat_mat,
            };
            eval_fold_avg(opp_reach, compat, payoffs[my_player])
        }
        TurnNode::AllInShowdown {
            p0_contrib,
            p1_contrib,
        } => eval_showdown_avg(
            opp_reach,
            &ranges.allin_win_mat,
            &ranges.allin_lose_mat,
            (*p0_contrib, *p1_contrib),
            my_player,
        ),
        TurnNode::RiverShowdown {
            river_idx,
            p0_contrib,
            p1_contrib,
        } => {
            let rm = &ranges.rivers[*river_idx];
            eval_showdown_avg(
                opp_reach,
                &rm.win_mat,
                &rm.lose_mat,
                (*p0_contrib, *p1_contrib),
                my_player,
            )
        }
        TurnNode::ChanceRiver {
            branch_offset,
            branch_len,
            ..
        } => eval_chance_branches_avg(arena, *branch_offset, *branch_len, |child_idx| {
            eval_turn_exact_avg(
                nodes,
                arena,
                ranges,
                child_idx,
                opp_reach,
                my_player,
                has_opp_lock,
            )
        }),
        TurnNode::Decision { river_idx, data } => {
            let opp_bases = match river_idx {
                Some(r_idx) => ranges.rivers[*r_idx].opp_base.as_slice(),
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
                    eval_turn_exact_avg(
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

fn eval_turn_opp_cfv_vec(
    nodes: &[TurnNode],
    ranges: &TurnRanges,
    node_idx: usize,
    hero_reach: &[f64],
    ctx: &OppCfvEvalCtx<'_>,
    out: &mut [f64; MAX_EXACT_BUCKETS],
) {
    let o_len = ranges.opp_buckets.len();
    let opp_player = 1 - ctx.my_player;
    match &nodes[node_idx] {
        TurnNode::Fold { river_idx, payoffs } => {
            let compat = match river_idx {
                Some(r_idx) => &ranges.rivers[*r_idx].compat_mat,
                None => &ranges.allin_compat_mat,
            };
            eval_fold_opp_cfv(hero_reach, compat, o_len, payoffs[opp_player], out);
        }
        TurnNode::AllInShowdown {
            p0_contrib,
            p1_contrib,
        } => {
            eval_showdown_opp_cfv(
                hero_reach,
                &ranges.allin_win_mat,
                &ranges.allin_lose_mat,
                o_len,
                (*p0_contrib, *p1_contrib),
                opp_player,
                out,
            );
        }
        TurnNode::RiverShowdown {
            river_idx,
            p0_contrib,
            p1_contrib,
        } => {
            let rm = &ranges.rivers[*river_idx];
            eval_showdown_opp_cfv(
                hero_reach,
                &rm.win_mat,
                &rm.lose_mat,
                o_len,
                (*p0_contrib, *p1_contrib),
                opp_player,
                out,
            );
        }
        TurnNode::ChanceRiver {
            branch_offset,
            branch_len,
            ..
        } => {
            out[..o_len].fill(0.0);
            let mut child_ev = [0.0f64; MAX_EXACT_BUCKETS];
            for &(child_idx, prob) in
                &ctx.arena.chance_branches[*branch_offset..*branch_offset + *branch_len]
            {
                eval_turn_opp_cfv_vec(nodes, ranges, child_idx, hero_reach, ctx, &mut child_ev);
                for o in 0..o_len {
                    out[o] += prob * child_ev[o];
                }
            }
        }
        TurnNode::Decision { river_idx, data } => {
            let opp_bases = match river_idx {
                Some(r_idx) => ranges.rivers[*r_idx].opp_base.as_slice(),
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
                    eval_turn_opp_cfv_vec(nodes, ranges, child_idx, next_hero, ctx, buf);
                },
            );
        }
    }
}

fn collect_turn_paths_rec(
    nodes: &[TurnNode],
    walk_cfg: &StreetPosteriorWalkCfg<'_>,
    ranges: &TurnRanges,
    stack_size: i32,
    node_idx: usize,
    cursor: &StreetPosteriorWalkCursor<'_>,
    out_paths: &mut Vec<StreetActionPosterior>,
) {
    let trans_pot = match &nodes[node_idx] {
        TurnNode::AllInShowdown {
            p0_contrib,
            p1_contrib,
        } => Some((p0_contrib + p1_contrib).round() as i32),
        TurnNode::ChanceRiver { pot, .. } => Some(*pot),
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
                eval_turn_opp_cfv_vec(nodes, ranges, node_idx, h_cond, eval_ctx, buf);
            },
        );
        return;
    }
    if let TurnNode::Decision {
        river_idx: None,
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
                collect_turn_paths_rec(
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

pub(super) fn collect_turn_street_posterior(
    nodes: &[TurnNode],
    arena: &ExactTreeArena,
    ranges: &TurnRanges,
    iter_ctx: &SubgameIterContext<'_>,
    board_4: [Card; TURN_BOARD_CARDS],
    has_opp_lock: bool,
) -> Option<SolvedStreetPosterior> {
    let hero_dist = iter_ctx.hero_reach_opt?;
    let root_actions_len = iter_ctx.hist_rounds[(ROUND_TURN - 1) as usize].len();
    let spec = StreetPosteriorSpec {
        round: ROUND_TURN,
        my_player: iter_ctx.my_player,
        board: &board_4,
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
            collect_turn_paths_rec(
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

fn eval_turn_pairwise_p0_ev_mat(
    nodes: &[TurnNode],
    arena: &ExactTreeArena,
    ranges: &TurnRanges,
    node_idx: usize,
    my_player: usize,
    out: &mut [f64],
) {
    let h_len = ranges.hero_buckets.len();
    let o_len = ranges.opp_buckets.len();
    let mat_len = h_len * o_len;
    match &nodes[node_idx] {
        TurnNode::Fold { river_idx, payoffs } => {
            let compat = match river_idx {
                Some(r_idx) => &ranges.rivers[*r_idx].compat_mat,
                None => &ranges.allin_compat_mat,
            };
            for c in 0..mat_len {
                out[c] = (compat[c] as f64) * payoffs[0];
            }
        }
        TurnNode::AllInShowdown {
            p0_contrib,
            p1_contrib,
        } => {
            for c in 0..mat_len {
                let (w0, l0) = if my_player == 0 {
                    (
                        ranges.allin_win_mat[c] as f64,
                        ranges.allin_lose_mat[c] as f64,
                    )
                } else {
                    (
                        ranges.allin_lose_mat[c] as f64,
                        ranges.allin_win_mat[c] as f64,
                    )
                };
                out[c] = w0 * p1_contrib - l0 * p0_contrib;
            }
        }
        TurnNode::RiverShowdown {
            river_idx,
            p0_contrib,
            p1_contrib,
        } => {
            let rm = &ranges.rivers[*river_idx];
            for c in 0..mat_len {
                let (w0, l0) = if my_player == 0 {
                    (rm.win_mat[c] as f64, rm.lose_mat[c] as f64)
                } else {
                    (rm.lose_mat[c] as f64, rm.win_mat[c] as f64)
                };
                out[c] = w0 * p1_contrib - l0 * p0_contrib;
            }
        }
        TurnNode::ChanceRiver {
            branch_offset,
            branch_len,
            ..
        } => {
            out[..mat_len].fill(0.0);
            let mut child_mat = vec![0.0f64; mat_len];
            for &(child_idx, prob) in
                &arena.chance_branches[*branch_offset..*branch_offset + *branch_len]
            {
                eval_turn_pairwise_p0_ev_mat(
                    nodes,
                    arena,
                    ranges,
                    child_idx,
                    my_player,
                    &mut child_mat,
                );
                for c in 0..mat_len {
                    out[c] += prob * child_mat[c];
                }
            }
        }
        TurnNode::Decision { data, .. } => {
            eval_decision_pairwise_p0_ev_mat(
                data,
                arena,
                h_len,
                o_len,
                my_player,
                out,
                |child_idx, child_buf| {
                    eval_turn_pairwise_p0_ev_mat(
                        nodes, arena, ranges, child_idx, my_player, child_buf,
                    );
                },
            );
        }
    }
}

/** Solves a Turn spot with exact 2-street PCFR+ and emits `(features, exact_delta_norm)` leaf samples. */
pub(in crate::cfr::subgame) fn solve_turn_leaf_samples(
    req: &super::super::leaf_training::LeafSpotSolveReq<'_>,
) -> Vec<super::super::leaf_net::LeafTrainingSample> {
    let iter_ctx = SubgameIterContext {
        hole: &req.hole,
        board: req.board,
        round: ROUND_TURN,
        hist_rounds: req.hist_rounds,
        contributions: req.contributions,
        raises_this_round: 0,
        my_player: 0,
        stack_size: req.stack_size,
        board_only_deck: &[],
        reach_dist: req.opp_dist,
        hero_reach_opt: Some(req.hero_dist),
    };
    let Some(ranges) = build_turn_ranges(req.hole, req.board, req.opp_dist, req.hero_dist, 12, 1)
    else {
        return Vec::new();
    };
    let board_4 = [req.board[0], req.board[1], req.board[2], req.board[3]];
    let placeholder_river = ranges.rivers[0].card;
    let root_game = build_exact_root_game(&iter_ctx, &board_4, &[placeholder_river], ROUND_TURN);
    let tree_cfg = TurnTreeCfg {
        my_player: 0,
        ranges: &ranges,
        opp_prior_bias: None,
        opp_profile: None,
        blueprint_root_opt: None,
        max_depth_streets: 2,
    };
    let mut nodes = Vec::with_capacity(512);
    let mut arena = ExactTreeArena::with_capacity(200_000, 16_384, 512);
    build_turn_node(&mut nodes, &mut arena, &root_game, None, None, &tree_cfg);
    let driver_cfg = super::super::exact_cfr::ExactDriverCfg {
        hero_reach_init: &ranges.hero_reach_init,
        opp_reach_init: &ranges.opp_reach_init,
        my_player: 0,
        has_opp_lock: false,
        use_safe_gadget: false,
        num_iters: 80,
        compute_root_evs: false,
        initial_opp_alt_ev: None,
        opp_ev_bounds: (-(req.stack_size as f64), req.stack_size as f64),
    };
    if run_exact_cfr_driver(
        &mut nodes,
        &mut arena,
        &driver_cfg,
        |n, ar, ws, sweep_cfg| traverse_turn_cfr(n, ar, &ranges, ws, 0, 0, sweep_cfg),
        |_, _, _| 0.0,
    )
    .is_none()
    {
        return Vec::new();
    }
    let h_len = ranges.hero_buckets.len();
    let o_len = ranges.opp_buckets.len();
    let mut ev_mat = vec![0.0f64; h_len * o_len];
    eval_turn_pairwise_p0_ev_mat(&nodes, &arena, &ranges, 0, 0, &mut ev_mat);

    let mut samples = Vec::with_capacity(h_len * o_len);
    for h in 0..h_len {
        let row = h * o_len;
        let hw = ranges.hero_reach_init[h];
        for o in 0..o_len {
            let cell = row + o;
            let ow = ranges.opp_reach_init[o];
            super::super::leaf_training::push_leaf_cell_sample(
                &mut samples,
                req.emit_cfg,
                (
                    ranges.allin_win_mat[cell] as f64,
                    ranges.allin_lose_mat[cell] as f64,
                    ranges.allin_compat_mat[cell] as f64,
                ),
                (ranges.hero_bases[h] as usize, ranges.opp_bases[o] as usize),
                ev_mat[cell],
                hw * ow,
            );
        }
    }
    samples
}
