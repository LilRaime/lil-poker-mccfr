/*!
 * Exact Deterministic Vectorized River CFR+ Solver.
 *
 * Compresses opponent and non-clairvoyant hero ranges into compact score-quantile
 * buckets (`<= 16`, with Hero's exact hand preserved in slot 0) and solves the
 * public River betting tree across blocker-aware showdown matrices with zero sampling noise.
 */

mod clustering;
mod eval;

pub(super) use eval::solve_river_leaf_samples;

use super::exact_cfr::{
    AvgEvalCfg, ExactDecisionData, ExactDecisionNode, ExactDriverCfg, ExactStep, ExactSweepCfg,
    ExactTreeArena, SolverWorkspace, fill_fold_ev_compat, fill_showdown_ev, run_exact_cfr_driver,
    traverse_exact_decision,
};
use super::exact_common::{
    DecisionNodeInitCfg, ExactSolveParams, ExactSolveResult, build_exact_root_game,
    count_active_combos, dynamic_street_bucket_cap, filter_exact_tree_actions_buf,
    push_decision_node_tables,
};
use super::solver::{OppStreetProfile, SubgameIterContext};
use crate::game::{
    config::{FOLD, HOLDEM_NUM_ACTIONS, ROUND_RIVER},
    holdem::TexasHoldemGame,
};
use clustering::{RiverRanges, build_river_ranges};
use eval::{eval_hero_exact_avg, project_cfv_to_river_buckets};

#[derive(Clone)]
enum RiverNode {
    Fold { payoffs: [f64; 2] },
    Showdown { p0_contrib: f64, p1_contrib: f64 },
    Decision(ExactDecisionData),
}

impl ExactDecisionNode for RiverNode {
    #[inline]
    fn decision(&self) -> Option<&ExactDecisionData> {
        match self {
            RiverNode::Decision(data) => Some(data),
            _ => None,
        }
    }
}

struct TreeBuildCfg<'a> {
    my_player: usize,
    ranges: &'a RiverRanges,
    opp_prior_bias: Option<(f64, f64)>,
    opp_profile: Option<OppStreetProfile>,
    blueprint_root_opt: Option<&'a [f64; HOLDEM_NUM_ACTIONS]>,
}

fn build_river_node(
    nodes: &mut Vec<RiverNode>,
    arena: &mut ExactTreeArena,
    game: &TexasHoldemGame,
    last_action: Option<u8>,
    cfg: &TreeBuildCfg<'_>,
) -> usize {
    let idx = nodes.len();
    if game.is_terminal() {
        if last_action == Some(FOLD) {
            nodes.push(RiverNode::Fold {
                payoffs: game.returns,
            });
        } else {
            nodes.push(RiverNode::Showdown {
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
        nodes.push(RiverNode::Showdown {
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
            my_player: cfg.my_player,
            is_root,
            legal,
            hero_bases: &cfg.ranges.hero_bases,
            opp_bases: &cfg.ranges.opp_bases,
            blueprint_root_opt: cfg.blueprint_root_opt,
            opp_prior_bias: cfg.opp_prior_bias,
            opp_profile: cfg.opp_profile,
        },
    );

    nodes.push(RiverNode::Fold {
        payoffs: [0.0, 0.0],
    });
    let mut children = [0usize; HOLDEM_NUM_ACTIONS];
    for &a in legal {
        let next_game = game.apply_action(a);
        children[a as usize] = build_river_node(nodes, arena, &next_game, Some(a), cfg);
    }

    let opp = 1 - cur_p;
    let facing_bet = game.contributions[opp] > game.contributions[cur_p];
    nodes[idx] = RiverNode::Decision(ExactDecisionData::new(
        cur_p, facing_bet, legal_buf, legal_len, children, tables,
    ));
    idx
}

fn traverse_river_cfr(
    nodes: &mut [RiverNode],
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
        RiverNode::Fold { payoffs } => {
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
        RiverNode::Showdown {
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
        RiverNode::Decision(_) => {}
    }

    traverse_exact_decision(
        nodes,
        arena,
        ws,
        ExactStep {
            depth,
            node_idx,
            h_len,
            o_len,
            cfg,
        },
        &ranges.opp_bases,
        |n, ar, w, d, c| traverse_river_cfr(n, ar, ranges, w, d, c, cfg),
    );
}

/** Runs exact deterministic vectorized PCFR+ on a 5-card River subgame. */
pub(super) fn solve_exact_river(
    iter_ctx: &SubgameIterContext<'_>,
    params: &ExactSolveParams<'_>,
) -> Option<ExactSolveResult> {
    let hero_dist = iter_ctx.hero_reach_opt?;
    let pot = iter_ctx.contributions[0] + iter_ctx.contributions[1];
    let eff_rem =
        (iter_ctx.stack_size - iter_ctx.contributions[0].max(iter_ctx.contributions[1])).max(0);
    let max_buckets = dynamic_street_bucket_cap(
        ROUND_RIVER,
        1,
        pot,
        eff_rem,
        count_active_combos(iter_ctx.reach_dist),
    );
    let ranges = build_river_ranges(
        *iter_ctx.hole,
        iter_ctx.board,
        iter_ctx.reach_dist,
        hero_dist,
        max_buckets,
    )?;

    let board_5 = [
        iter_ctx.board[0],
        iter_ctx.board[1],
        iter_ctx.board[2],
        iter_ctx.board[3],
        iter_ctx.board[4],
    ];
    let root_game = build_exact_root_game(iter_ctx, &board_5, &[], ROUND_RIVER);

    let cfg = TreeBuildCfg {
        my_player: iter_ctx.my_player,
        ranges: &ranges,
        opp_prior_bias: params.opp_prior_bias,
        opp_profile: params.opp_profile,
        blueprint_root_opt: params.blueprint_root_opt,
    };
    let mut nodes = Vec::with_capacity(128);
    let mut arena = ExactTreeArena::with_capacity(16_384, 2_048, 0);
    build_river_node(&mut nodes, &mut arena, &root_game, None, &cfg);

    let has_opp_lock = params.opp_prior_bias.is_some()
        || params
            .opp_profile
            .is_some_and(OppStreetProfile::has_significant_deviation);
    let prior_opp_alt_ev = params
        .prior_opp_cfv
        .and_then(|c| project_cfv_to_river_buckets(c, &ranges.opp_buckets));
    let driver_cfg = ExactDriverCfg {
        hero_reach_init: &ranges.hero_reach_init,
        opp_reach_init: &ranges.opp_reach_init,
        my_player: iter_ctx.my_player,
        has_opp_lock,
        use_safe_gadget: params.safe_gadget && params.icm_bf <= 1.0 + 1e-9,
        num_iters: (params.effective_iterations / 4).clamp(96, 400),
        compute_root_evs: params.compute_root_evs,
        initial_opp_alt_ev: prior_opp_alt_ev.as_deref(),
        opp_ev_bounds: (-(iter_ctx.stack_size as f64), iter_ctx.stack_size as f64),
        icm_bf: params.icm_bf,
    };
    run_exact_cfr_driver(
        &mut nodes,
        &mut arena,
        &driver_cfg,
        |n, ar, ws, sweep_cfg| traverse_river_cfr(n, ar, &ranges, ws, 0, 0, sweep_cfg),
        |n, ar, child_idx| {
            eval_hero_exact_avg(
                n,
                ar,
                &ranges,
                child_idx,
                &ranges.opp_reach_init,
                AvgEvalCfg {
                    my_player: iter_ctx.my_player,
                    has_opp_lock,
                    icm_bf: params.icm_bf,
                },
            )
        },
    )
}
