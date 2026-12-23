/*! Average-Strategy EV, CFV Projection, and Leaf-Sample Extraction for Exact River Solver */

use super::super::exact_cfr::{
    ExactDriverCfg, ExactTreeArena, eval_decision_pairwise_p0_ev_mat, eval_exact_decision_avg,
    eval_fold_avg, eval_showdown_avg, run_exact_cfr_driver,
};
use super::super::exact_common::build_exact_root_game;
use super::super::reach::{CachedStreetCfv, combo_index_from_ids};
use super::super::solver::SubgameIterContext;
use super::clustering::{RiverBucket, RiverRanges, build_river_ranges};
use super::{RiverNode, TreeBuildCfg, build_river_node, traverse_river_cfr};
use crate::game::config::ROUND_RIVER;

pub(super) fn eval_hero_exact_avg(
    nodes: &[RiverNode],
    arena: &ExactTreeArena,
    ranges: &RiverRanges,
    node_idx: usize,
    opp_reach: &[f64],
    my_player: usize,
    has_opp_lock: bool,
) -> f64 {
    match &nodes[node_idx] {
        RiverNode::Fold { payoffs } => {
            eval_fold_avg(opp_reach, &ranges.compat_mat, payoffs[my_player])
        }
        RiverNode::Showdown {
            p0_contrib,
            p1_contrib,
        } => eval_showdown_avg(
            opp_reach,
            &ranges.win_mat,
            &ranges.lose_mat,
            (*p0_contrib, *p1_contrib),
            my_player,
        ),
        RiverNode::Decision(data) => eval_exact_decision_avg(
            data,
            arena,
            &ranges.opp_bases,
            opp_reach,
            my_player,
            has_opp_lock,
            |child_idx, next_opp| {
                eval_hero_exact_avg(
                    nodes,
                    arena,
                    ranges,
                    child_idx,
                    next_opp,
                    my_player,
                    has_opp_lock,
                )
            },
        ),
    }
}

pub(super) fn project_cfv_to_river_buckets(
    cfv: &CachedStreetCfv,
    opp_buckets: &[RiverBucket],
) -> Option<Vec<f64>> {
    let mut out = Vec::with_capacity(opp_buckets.len());
    let mut any_valid = false;
    for rb in opp_buckets {
        let mut w_sum = 0.0f64;
        let mut v_sum = 0.0f64;
        for &(_, id0, id1, w) in &rb.combos {
            if id0 == id1 || !w.is_finite() || w <= 0.0 {
                continue;
            }
            let v = cfv.cfvs[combo_index_from_ids(id0, id1)];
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

fn eval_river_pairwise_p0_ev_mat(
    nodes: &[RiverNode],
    arena: &ExactTreeArena,
    ranges: &RiverRanges,
    node_idx: usize,
    my_player: usize,
    out: &mut [f64],
) {
    let h_len = ranges.hero_buckets.len();
    let o_len = ranges.opp_buckets.len();
    let mat_len = h_len * o_len;
    match &nodes[node_idx] {
        RiverNode::Fold { payoffs } => {
            for c in 0..mat_len {
                out[c] = (ranges.compat_mat[c] as f64) * payoffs[0];
            }
        }
        RiverNode::Showdown {
            p0_contrib,
            p1_contrib,
        } => {
            for c in 0..mat_len {
                let (w0, l0) = if my_player == 0 {
                    (ranges.win_mat[c] as f64, ranges.lose_mat[c] as f64)
                } else {
                    (ranges.lose_mat[c] as f64, ranges.win_mat[c] as f64)
                };
                out[c] = w0 * p1_contrib - l0 * p0_contrib;
            }
        }
        RiverNode::Decision(data) => {
            eval_decision_pairwise_p0_ev_mat(
                data,
                arena,
                h_len,
                o_len,
                my_player,
                out,
                |child_idx, child_buf| {
                    eval_river_pairwise_p0_ev_mat(
                        nodes, arena, ranges, child_idx, my_player, child_buf,
                    );
                },
            );
        }
    }
}

/** Solves a River spot with exact PCFR+ and emits `(features, exact_delta_norm)` leaf samples. */
pub(in crate::cfr::subgame) fn solve_river_leaf_samples(
    req: &super::super::leaf_training::LeafSpotSolveReq<'_>,
) -> Vec<super::super::leaf_net::LeafTrainingSample> {
    let iter_ctx = SubgameIterContext {
        hole: &req.hole,
        board: req.board,
        round: ROUND_RIVER,
        hist_rounds: req.hist_rounds,
        contributions: req.contributions,
        raises_this_round: 0,
        my_player: 0,
        stack_size: req.stack_size,
        board_only_deck: &[],
        reach_dist: req.opp_dist,
        hero_reach_opt: Some(req.hero_dist),
    };
    let Some(ranges) = build_river_ranges(req.hole, req.board, req.opp_dist, req.hero_dist, 16)
    else {
        return Vec::new();
    };
    let board_5 = [
        req.board[0],
        req.board[1],
        req.board[2],
        req.board[3],
        req.board[4],
    ];
    let root_game = build_exact_root_game(&iter_ctx, &board_5, &[], ROUND_RIVER);
    let tree_cfg = TreeBuildCfg {
        my_player: 0,
        ranges: &ranges,
        opp_prior_bias: None,
        opp_profile: None,
        blueprint_root_opt: None,
    };
    let mut nodes = Vec::with_capacity(128);
    let mut arena = ExactTreeArena::with_capacity(16_384, 2_048, 0);
    build_river_node(&mut nodes, &mut arena, &root_game, None, &tree_cfg);
    let driver_cfg = ExactDriverCfg {
        hero_reach_init: &ranges.hero_reach_init,
        opp_reach_init: &ranges.opp_reach_init,
        my_player: 0,
        has_opp_lock: false,
        use_safe_gadget: false,
        num_iters: 140,
        compute_root_evs: false,
        initial_opp_alt_ev: None,
        opp_ev_bounds: (-(req.stack_size as f64), req.stack_size as f64),
    };
    if run_exact_cfr_driver(
        &mut nodes,
        &mut arena,
        &driver_cfg,
        |n, ar, ws, sweep_cfg| traverse_river_cfr(n, ar, &ranges, ws, 0, 0, sweep_cfg),
        |_, _, _| 0.0,
    )
    .is_none()
    {
        return Vec::new();
    }
    let h_len = ranges.hero_buckets.len();
    let o_len = ranges.opp_buckets.len();
    let mut ev_mat = vec![0.0f64; h_len * o_len];
    eval_river_pairwise_p0_ev_mat(&nodes, &arena, &ranges, 0, 0, &mut ev_mat);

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
                    ranges.win_mat[cell] as f64,
                    ranges.lose_mat[cell] as f64,
                    ranges.compat_mat[cell] as f64,
                ),
                (ranges.hero_bases[h] as usize, ranges.opp_bases[o] as usize),
                ev_mat[cell],
                hw * ow,
            );
        }
    }
    samples
}
