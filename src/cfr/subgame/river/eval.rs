/*! Clustered Leaf-Sample Extraction for Offline `LeafValueNet` Training (River Spots). */

use super::clustering::{RiverRanges, build_river_ranges};
use crate::{
    cfr::subgame::{
        exact_cfr::{
            ExactDecisionData, ExactDecisionNode, ExactDriverCfg, ExactSweepCfg, ExactTreeArena,
            SolverWorkspace, eval_decision_pairwise_p0_ev_mat, fill_fold_ev_compat,
            fill_showdown_ev, run_exact_cfr_driver, traverse_exact_decision,
        },
        exact_common::{
            DecisionNodeInitCfg, build_exact_root_game, filter_exact_tree_actions_buf,
            push_decision_node_tables,
        },
        solver::SubgameIterContext,
    },
    game::{
        config::{FOLD, HOLDEM_NUM_ACTIONS, ROUND_RIVER},
        holdem::TexasHoldemGame,
    },
};

#[derive(Clone)]
enum ClusteredRiverNode {
    Fold { payoffs: [f64; 2] },
    Showdown { p0_contrib: f64, p1_contrib: f64 },
    Decision(ExactDecisionData),
}

impl ExactDecisionNode for ClusteredRiverNode {
    #[inline]
    fn decision(&self) -> Option<&ExactDecisionData> {
        match self {
            ClusteredRiverNode::Decision(data) => Some(data),
            _ => None,
        }
    }
}

fn build_clustered_river_node(
    nodes: &mut Vec<ClusteredRiverNode>,
    arena: &mut ExactTreeArena,
    game: &TexasHoldemGame,
    last_action: Option<u8>,
    ranges: &RiverRanges,
) -> usize {
    let idx = nodes.len();
    if game.is_terminal() {
        if last_action == Some(FOLD) {
            nodes.push(ClusteredRiverNode::Fold {
                payoffs: game.returns,
            });
        } else {
            nodes.push(ClusteredRiverNode::Showdown {
                p0_contrib: game.contributions[0] as f64,
                p1_contrib: game.contributions[1] as f64,
            });
        }
        return idx;
    }

    let is_root = idx == 0;
    let cur_p = game.current_player();
    let mut legal_buf = [0u8; HOLDEM_NUM_ACTIONS];
    let legal_len = filter_exact_tree_actions_buf(game, cur_p, is_root, 2, &mut legal_buf);
    if legal_len == 0 {
        nodes.push(ClusteredRiverNode::Showdown {
            p0_contrib: game.contributions[0] as f64,
            p1_contrib: game.contributions[1] as f64,
        });
        return idx;
    }

    let legal = &legal_buf[..legal_len];
    let tables = push_decision_node_tables(
        arena,
        game,
        &DecisionNodeInitCfg {
            cur_p,
            my_player: 0,
            is_root,
            legal,
            hero_bases: &ranges.hero_bases,
            opp_bases: &ranges.opp_bases,
            blueprint_root_opt: None,
            opp_prior_bias: None,
            opp_profile: None,
        },
    );

    nodes.push(ClusteredRiverNode::Fold {
        payoffs: [0.0, 0.0],
    });
    let mut children = [0usize; HOLDEM_NUM_ACTIONS];
    for &a in legal {
        let next_game = game.apply_action(a);
        children[a as usize] =
            build_clustered_river_node(nodes, arena, &next_game, Some(a), ranges);
    }

    let opp = 1 - cur_p;
    let facing_bet = game.contributions[opp] > game.contributions[cur_p];
    nodes[idx] = ClusteredRiverNode::Decision(ExactDecisionData::new(
        cur_p, facing_bet, legal_buf, legal_len, children, tables,
    ));
    idx
}

fn traverse_clustered_river_cfr(
    nodes: &mut [ClusteredRiverNode],
    arena: &mut ExactTreeArena,
    ranges: &RiverRanges,
    ws: &mut SolverWorkspace,
    depth: usize,
    node_idx: usize,
    cfg: ExactSweepCfg,
) {
    ws.ensure_depth(depth + 1);
    let h_len = ranges.hero_buckets.len();
    let o_len = ranges.opp_buckets.len();

    match &nodes[node_idx] {
        ClusteredRiverNode::Fold { payoffs } => {
            fill_fold_ev_compat(
                &mut ws.frames[depth],
                &ranges.compat_mat,
                h_len,
                o_len,
                cfg,
                payoffs[cfg.player],
            );
            return;
        }
        ClusteredRiverNode::Showdown {
            p0_contrib,
            p1_contrib,
        } => {
            fill_showdown_ev(
                &mut ws.frames[depth],
                &ranges.win_mat,
                &ranges.lose_mat,
                (h_len, o_len),
                (*p0_contrib, *p1_contrib),
                cfg,
            );
            return;
        }
        ClusteredRiverNode::Decision(_) => {}
    }

    traverse_exact_decision(
        nodes,
        arena,
        ws,
        super::super::exact_cfr::ExactStep {
            depth,
            node_idx,
            h_len,
            o_len,
            cfg,
        },
        &ranges.opp_bases,
        |n, ar, w, d, c| traverse_clustered_river_cfr(n, ar, ranges, w, d, c, cfg),
    );
}

fn eval_river_pairwise_p0_ev_mat(
    nodes: &[ClusteredRiverNode],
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
        ClusteredRiverNode::Fold { payoffs } => {
            for c in 0..mat_len {
                out[c] = (ranges.compat_mat[c] as f64) * payoffs[0];
            }
        }
        ClusteredRiverNode::Showdown {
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
        ClusteredRiverNode::Decision(data) => {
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
    let mut nodes = Vec::with_capacity(128);
    let mut arena = ExactTreeArena::with_capacity(16_384, 0, 0);
    build_clustered_river_node(&mut nodes, &mut arena, &root_game, None, &ranges);
    let driver_cfg = ExactDriverCfg {
        hero_reach_init: &ranges.hero_reach_init,
        opp_reach_init: &ranges.opp_reach_init,
        my_player: 0,
        rnr_p: 0.0,
        use_safe_gadget: false,
        num_iters: 140,
        compute_root_evs: false,
        initial_opp_alt_ev: None,
        opp_ev_bounds: (-(req.stack_size as f64), req.stack_size as f64),
        icm_bf: 1.0,
        deadline: None,
    };
    if run_exact_cfr_driver(
        &mut nodes,
        &mut arena,
        &driver_cfg,
        |n, ar, ws, sweep_cfg| traverse_clustered_river_cfr(n, ar, &ranges, ws, 0, 0, sweep_cfg),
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
