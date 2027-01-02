/*!
 * Exact Deterministic Vectorized 2-Street Turn+River CFR+ Solver.
 *
 * Compresses Turn ranges into `(base_bucket, score)` quantile buckets (`<= 18`, with
 * Hero's exact hand preserved in slot 0), evaluating `<= 12` stratified River board runouts
 * and stratum-weighted All-In River expectations with blocker-aware compatibility matrices.
 */

mod eval;
mod exact_combo;

pub(super) use eval::solve_turn_leaf_samples;

use rayon::prelude::*;

use super::{
    exact_cfr::{
        AvgEvalCfg, ExactDecisionData, ExactDecisionNode, ExactDriverCfg, ExactStep, ExactSweepCfg,
        ExactTreeArena, SolverWorkspace, fill_fold_ev_compat, fill_showdown_ev,
        run_exact_cfr_driver, traverse_chance_branches, traverse_exact_decision,
    },
    exact_common::{
        ClusteredStreetRanges, EquitySumMats, EvalBucketGrid, ExactSolveParams, ExactSolveResult,
        OppComboTotals, RangeBucket, RunoutBranchMatrix, ScoredCardCombo, StreetDecisionPrepCfg,
        accum_valid_runout_into_sums, board_leaf_texture, build_clustered_street_ranges,
        build_exact_root_game, compute_runout_equity_mats, count_active_combos,
        dynamic_street_bucket_cap, eval_bucket_combos_excluding, prepare_street_decision_node,
        project_cfv_to_range_buckets, select_stratified_cards,
    },
    reach::OpponentReachDistribution,
    solver::{OppStreetProfile, SubgameIterContext},
};
use crate::{
    cfr::abstraction::postflop_equity_bucket_with_score,
    game::{
        config::{FOLD, HOLDEM_NUM_ACTIONS, ROUND_RIVER, ROUND_TURN},
        holdem::{ALL_52_CARDS, Board, Card, DeckRemaining, TexasHoldemGame},
    },
};
use eval::{collect_turn_street_posterior, eval_turn_exact_avg};

const MAX_STRATIFIED_RIVERS: usize = 16;
const TURN_BOARD_CARDS: usize = 4;

struct TurnRanges {
    hero_buckets: Vec<RangeBucket>,
    opp_buckets: Vec<RangeBucket>,
    hero_bases: Vec<u8>,
    opp_bases: Vec<u8>,
    hero_reach_init: Vec<f64>,
    opp_reach_init: Vec<f64>,
    allin_win_mat: Vec<f32>,
    allin_lose_mat: Vec<f32>,
    allin_compat_mat: Vec<f32>,
    rivers: Vec<RunoutBranchMatrix>,
}

enum TurnNode {
    Fold {
        river_idx: Option<usize>,
        payoffs: [f64; 2],
    },
    AllInShowdown {
        p0_contrib: f64,
        p1_contrib: f64,
    },
    RiverShowdown {
        river_idx: usize,
        p0_contrib: f64,
        p1_contrib: f64,
    },
    ChanceRiver {
        branch_offset: usize,
        branch_len: usize,
        pot: i32,
    },
    Decision {
        river_idx: Option<usize>,
        data: ExactDecisionData,
    },
}

impl ExactDecisionNode for TurnNode {
    #[inline]
    fn decision(&self) -> Option<&ExactDecisionData> {
        match self {
            TurnNode::Decision { data, .. } => Some(data),
            _ => None,
        }
    }
}

fn compute_turn_river_branch(
    clustered: &ClusteredStreetRanges,
    board_4: [Card; TURN_BOARD_CARDS],
    river_card: Card,
    prob: f64,
) -> (RunoutBranchMatrix, Vec<u8>) {
    let h_len = clustered.hero_buckets.len();
    let o_len = clustered.opp_buckets.len();
    let board_5 = [board_4[0], board_4[1], board_4[2], board_4[3], river_card];
    let excluded = [river_card];
    let mut hero_eval: Vec<Vec<ScoredCardCombo>> = vec![Vec::new(); h_len];
    let mut opp_eval: Vec<Vec<ScoredCardCombo>> = vec![Vec::new(); o_len];
    let mut opp_totals: Vec<OppComboTotals> = Vec::with_capacity(o_len);
    let mut opp_valid = vec![false; o_len];
    let mut hero_valid = vec![false; h_len];
    let mut r_hero_base = vec![0u8; h_len];
    let mut r_opp_base = vec![0u8; o_len];

    for (h, hb) in clustered.hero_buckets.iter().enumerate() {
        if let Some((best_combo, best_score)) =
            eval_bucket_combos_excluding(hb, &board_5, &excluded, &mut hero_eval[h])
        {
            hero_valid[h] = true;
            r_hero_base[h] =
                postflop_equity_bucket_with_score(&best_combo, &board_5, best_score) as u8;
        }
    }
    for (o, ob) in clustered.opp_buckets.iter().enumerate() {
        if let Some((best_combo, best_score)) =
            eval_bucket_combos_excluding(ob, &board_5, &excluded, &mut opp_eval[o])
        {
            opp_valid[o] = true;
            r_opp_base[o] =
                postflop_equity_bucket_with_score(&best_combo, &board_5, best_score) as u8;
            opp_totals.push(OppComboTotals::from_combos(&opp_eval[o]));
        } else {
            opp_totals.push(OppComboTotals::from_combos(&[]));
        }
    }

    let grid = EvalBucketGrid {
        hero_eval: &hero_eval,
        hero_valid: &hero_valid,
        opp_eval: &opp_eval,
        opp_valid: &opp_valid,
        opp_totals: &opp_totals,
    };
    let (s_win, s_lose, s_compat, s_valid) = compute_runout_equity_mats(&grid);
    let tex = board_leaf_texture(&board_5);
    (
        RunoutBranchMatrix {
            card: river_card,
            prob,
            win_mat: s_win,
            lose_mat: s_lose,
            compat_mat: s_compat,
            hero_base: r_hero_base,
            opp_base: r_opp_base,
            board_paired: tex.paired,
            board_flush_danger: tex.flush_danger,
            board_straight_danger: tex.straight_danger,
        },
        s_valid,
    )
}

fn build_turn_ranges(
    hole: [Card; 2],
    board: &[Card],
    opp_dist: &OpponentReachDistribution,
    hero_dist: &OpponentReachDistribution,
    max_buckets: usize,
    max_rivers: usize,
    threads: usize,
) -> Option<TurnRanges> {
    if board.len() != TURN_BOARD_CARDS {
        return None;
    }
    let board_4: [Card; TURN_BOARD_CARDS] = [board[0], board[1], board[2], board[3]];
    let clustered =
        build_clustered_street_ranges(hole, &board_4, opp_dist, hero_dist, max_buckets)?;

    let all_rivers: Vec<Card> = ALL_52_CARDS
        .iter()
        .copied()
        .filter(|c| !hole.contains(c) && !board_4.contains(c))
        .collect();
    let selected = select_stratified_cards(
        &all_rivers,
        &board_4,
        max_rivers.clamp(1, MAX_STRATIFIED_RIVERS),
    );
    if selected.is_empty() {
        return None;
    }

    let built: Vec<(RunoutBranchMatrix, Vec<u8>)> = if threads > 1 && selected.len() > 1 {
        selected
            .par_iter()
            .map(|&(river_card, prob)| {
                compute_turn_river_branch(&clustered, board_4, river_card, prob)
            })
            .collect()
    } else {
        selected
            .iter()
            .map(|&(river_card, prob)| {
                compute_turn_river_branch(&clustered, board_4, river_card, prob)
            })
            .collect()
    };

    let mat_len = clustered.hero_buckets.len() * clustered.opp_buckets.len();
    let mut allin_sums = EquitySumMats::zeros(mat_len);
    let mut rivers = Vec::with_capacity(built.len());
    for (branch, valid) in built {
        accum_valid_runout_into_sums(branch.prob, &branch, &valid, &mut allin_sums);
        rivers.push(branch);
    }

    let (allin_win_mat, allin_lose_mat, allin_compat_mat) = allin_sums.normalize();

    Some(TurnRanges {
        hero_buckets: clustered.hero_buckets,
        opp_buckets: clustered.opp_buckets,
        hero_bases: clustered.hero_bases,
        opp_bases: clustered.opp_bases,
        hero_reach_init: clustered.hero_reach_init,
        opp_reach_init: clustered.opp_reach_init,
        allin_win_mat,
        allin_lose_mat,
        allin_compat_mat,
        rivers,
    })
}

struct TurnTreeCfg<'a> {
    my_player: usize,
    ranges: &'a TurnRanges,
    opp_prior_bias: Option<(f64, f64)>,
    opp_profile: Option<OppStreetProfile>,
    blueprint_root_opt: Option<&'a [f64; HOLDEM_NUM_ACTIONS]>,
    max_depth_streets: u8,
}

fn build_turn_node(
    nodes: &mut Vec<TurnNode>,
    arena: &mut ExactTreeArena,
    game: &TexasHoldemGame,
    last_action: Option<u8>,
    river_idx: Option<usize>,
    cfg: &TurnTreeCfg<'_>,
) -> usize {
    let idx = nodes.len();
    if game.is_terminal() {
        let node = if last_action == Some(FOLD) {
            TurnNode::Fold {
                river_idx,
                payoffs: game.returns,
            }
        } else if let Some(r_idx) = river_idx {
            TurnNode::RiverShowdown {
                river_idx: r_idx,
                p0_contrib: game.contributions[0] as f64,
                p1_contrib: game.contributions[1] as f64,
            }
        } else {
            TurnNode::AllInShowdown {
                p0_contrib: game.contributions[0] as f64,
                p1_contrib: game.contributions[1] as f64,
            }
        };
        nodes.push(node);
        return idx;
    }

    if river_idx.is_none() && game.round == ROUND_RIVER {
        let all_in_or_depth1 = cfg.max_depth_streets <= 1
            || game.contributions[0] >= game.stack_size
            || game.contributions[1] >= game.stack_size;
        if all_in_or_depth1 {
            nodes.push(TurnNode::AllInShowdown {
                p0_contrib: game.contributions[0] as f64,
                p1_contrib: game.contributions[1] as f64,
            });
            return idx;
        }
        let trans_pot = game.contributions[0] + game.contributions[1];
        nodes.push(TurnNode::ChanceRiver {
            branch_offset: 0,
            branch_len: 0,
            pot: trans_pot,
        });
        let mut branches = [(0usize, 0.0f64); MAX_STRATIFIED_RIVERS];
        let n_rivers = cfg.ranges.rivers.len().min(MAX_STRATIFIED_RIVERS);
        let prefix = [game.board[0], game.board[1], game.board[2], game.board[3]];
        for (r_idx, sr) in cfg.ranges.rivers.iter().take(n_rivers).enumerate() {
            let mut river_game = *game;
            river_game.board =
                Board::from_slice(&[prefix[0], prefix[1], prefix[2], prefix[3], sr.card]);
            river_game.deck_remaining = DeckRemaining::from_slice(&[]);
            let child = build_turn_node(nodes, arena, &river_game, None, Some(r_idx), cfg);
            branches[r_idx] = (child, sr.prob);
        }
        let (branch_offset, branch_len) = arena.push_chance_branches(&branches[..n_rivers]);
        nodes[idx] = TurnNode::ChanceRiver {
            branch_offset,
            branch_len,
            pot: trans_pot,
        };
        return idx;
    }

    let is_root = idx == 0;
    let (h_bases, o_bases) = match river_idx {
        Some(r_idx) => (
            cfg.ranges.rivers[r_idx].hero_base.as_slice(),
            cfg.ranges.rivers[r_idx].opp_base.as_slice(),
        ),
        None => (
            cfg.ranges.hero_bases.as_slice(),
            cfg.ranges.opp_bases.as_slice(),
        ),
    };
    let Some(prep) = prepare_street_decision_node(
        arena,
        game,
        is_root,
        river_idx.is_some(),
        &StreetDecisionPrepCfg {
            my_player: cfg.my_player,
            hero_bases: h_bases,
            opp_bases: o_bases,
            blueprint_root_opt: cfg.blueprint_root_opt,
            opp_prior_bias: cfg.opp_prior_bias,
            opp_profile: cfg.opp_profile,
        },
    ) else {
        let node = match river_idx {
            Some(r_idx) => TurnNode::RiverShowdown {
                river_idx: r_idx,
                p0_contrib: game.contributions[0] as f64,
                p1_contrib: game.contributions[1] as f64,
            },
            None => TurnNode::AllInShowdown {
                p0_contrib: game.contributions[0] as f64,
                p1_contrib: game.contributions[1] as f64,
            },
        };
        nodes.push(node);
        return idx;
    };

    nodes.push(TurnNode::Fold {
        river_idx,
        payoffs: [0.0, 0.0],
    });
    let mut children = [0usize; HOLDEM_NUM_ACTIONS];
    for &a in &prep.legal_buf[..prep.legal_len] {
        let next_game = game.apply_action(a);
        children[a as usize] = build_turn_node(nodes, arena, &next_game, Some(a), river_idx, cfg);
    }

    nodes[idx] = TurnNode::Decision {
        river_idx,
        data: ExactDecisionData::new(
            prep.cur_p,
            prep.facing_bet,
            prep.legal_buf,
            prep.legal_len,
            children,
            prep.tables,
        ),
    };
    idx
}

fn traverse_turn_cfr(
    nodes: &mut [TurnNode],
    arena: &mut ExactTreeArena,
    ranges: &TurnRanges,
    ws: &mut SolverWorkspace,
    depth: usize,
    node_idx: usize,
    cfg: ExactSweepCfg,
) {
    ws.ensure_depth(depth + 1);
    let h_len = ranges.hero_buckets.len();
    let o_len = ranges.opp_buckets.len();

    let r_idx_opt = match &nodes[node_idx] {
        TurnNode::Fold { river_idx, payoffs } => {
            let compat_mat = match river_idx {
                Some(r_idx) => &ranges.rivers[*r_idx].compat_mat,
                None => &ranges.allin_compat_mat,
            };
            fill_fold_ev_compat(
                &mut ws.frames[depth],
                compat_mat,
                h_len,
                o_len,
                cfg,
                payoffs[cfg.player],
            );
            return;
        }
        TurnNode::AllInShowdown {
            p0_contrib,
            p1_contrib,
        } => {
            fill_showdown_ev(
                &mut ws.frames[depth],
                &ranges.allin_win_mat,
                &ranges.allin_lose_mat,
                (h_len, o_len),
                (*p0_contrib, *p1_contrib),
                cfg,
            );
            return;
        }
        TurnNode::RiverShowdown {
            river_idx,
            p0_contrib,
            p1_contrib,
        } => {
            let rm = &ranges.rivers[*river_idx];
            fill_showdown_ev(
                &mut ws.frames[depth],
                &rm.win_mat,
                &rm.lose_mat,
                (h_len, o_len),
                (*p0_contrib, *p1_contrib),
                cfg,
            );
            return;
        }
        TurnNode::ChanceRiver {
            branch_offset,
            branch_len,
            ..
        } => {
            let mut branches_buf = [(0usize, 0.0f64); MAX_STRATIFIED_RIVERS];
            let n_br = (*branch_len).min(MAX_STRATIFIED_RIVERS);
            branches_buf[..n_br]
                .copy_from_slice(&arena.chance_branches[*branch_offset..*branch_offset + n_br]);
            traverse_chance_branches(
                nodes,
                arena,
                ws,
                depth,
                (h_len, o_len),
                &branches_buf[..n_br],
                |n, ar, w, d, c| traverse_turn_cfr(n, ar, ranges, w, d, c, cfg),
            );
            return;
        }
        TurnNode::Decision { river_idx, .. } => *river_idx,
    };

    let opp_bases = match r_idx_opt {
        Some(r_idx) => ranges.rivers[r_idx].opp_base.as_slice(),
        None => ranges.opp_bases.as_slice(),
    };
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
        opp_bases,
        |n, ar, w, d, c| traverse_turn_cfr(n, ar, ranges, w, d, c, cfg),
    );
}

/** Runs exact deterministic vectorized 2-street PCFR+ on a 4-card Turn subgame. */
pub(super) fn solve_exact_turn(
    iter_ctx: &SubgameIterContext<'_>,
    params: &ExactSolveParams<'_>,
) -> Option<ExactSolveResult> {
    if let Some(res) = exact_combo::try_solve_exact_combo_turn(iter_ctx, params) {
        return Some(res);
    }
    let hero_dist = iter_ctx.hero_reach_opt?;
    let pot = iter_ctx.contributions[0] + iter_ctx.contributions[1];
    let eff_rem =
        (iter_ctx.stack_size - iter_ctx.contributions[0].max(iter_ctx.contributions[1])).max(0);
    let max_buckets = dynamic_street_bucket_cap(
        ROUND_TURN,
        params.effective_max_depth,
        pot,
        eff_rem,
        count_active_combos(iter_ctx.reach_dist),
    );
    let max_rivers = if eff_rem <= pot.saturating_mul(5) / 2 {
        MAX_STRATIFIED_RIVERS
    } else if eff_rem <= pot.saturating_mul(6) {
        12
    } else {
        10
    };
    let ranges = build_turn_ranges(
        *iter_ctx.hole,
        iter_ctx.board,
        iter_ctx.reach_dist,
        hero_dist,
        max_buckets,
        max_rivers,
        params.threads,
    )?;

    let board_4 = [
        iter_ctx.board[0],
        iter_ctx.board[1],
        iter_ctx.board[2],
        iter_ctx.board[3],
    ];
    let placeholder_river = ranges.rivers[0].card;
    let root_game = build_exact_root_game(iter_ctx, &board_4, &[placeholder_river], ROUND_TURN);

    let cfg = TurnTreeCfg {
        my_player: iter_ctx.my_player,
        ranges: &ranges,
        opp_prior_bias: params.opp_prior_bias,
        opp_profile: params.opp_profile,
        blueprint_root_opt: params.blueprint_root_opt,
        max_depth_streets: params.effective_max_depth,
    };
    let mut nodes = Vec::with_capacity(512);
    let mut arena = ExactTreeArena::with_capacity(200_000, 16_384, 512);
    build_turn_node(&mut nodes, &mut arena, &root_game, None, None, &cfg);

    let rnr_p = super::rnr::compute_rnr_confidence(params.opp_prior_bias, params.opp_profile);
    let o_len = ranges.opp_reach_init.len();
    let free_opp_init: Vec<f64> = ranges
        .opp_reach_init
        .iter()
        .map(|&w| w * (1.0 - rnr_p))
        .collect();
    let fix_opp_init: Vec<f64> = if rnr_p > 1e-6 {
        ranges.opp_reach_init.iter().map(|&w| w * rnr_p).collect()
    } else {
        Vec::new()
    };
    let prior_opp_alt_ev = params
        .prior_opp_cfv
        .and_then(|c| project_cfv_to_range_buckets(c, &ranges.opp_buckets));
    let driver_cfg = ExactDriverCfg {
        hero_reach_init: &ranges.hero_reach_init,
        opp_reach_init: &ranges.opp_reach_init,
        my_player: iter_ctx.my_player,
        rnr_p,
        use_safe_gadget: params.safe_gadget && params.icm_bf <= 1.0 + 1e-9,
        num_iters: (params.effective_iterations / 14).clamp(64, 140),
        compute_root_evs: params.compute_root_evs,
        initial_opp_alt_ev: prior_opp_alt_ev.as_deref(),
        opp_ev_bounds: (-(iter_ctx.stack_size as f64), iter_ctx.stack_size as f64),
        icm_bf: params.icm_bf,
        deadline: params.deadline,
    };
    let mut res = run_exact_cfr_driver(
        &mut nodes,
        &mut arena,
        &driver_cfg,
        |n, ar, ws, sweep_cfg| traverse_turn_cfr(n, ar, &ranges, ws, 0, 0, sweep_cfg),
        |n, ar, child_idx| {
            eval_turn_exact_avg(
                n,
                ar,
                &ranges,
                child_idx,
                &free_opp_init[..o_len],
                &fix_opp_init,
                AvgEvalCfg {
                    my_player: iter_ctx.my_player,
                    rnr_p,
                    icm_bf: params.icm_bf,
                },
            )
        },
    )?;
    res.solved_posterior =
        collect_turn_street_posterior(&nodes, &arena, &ranges, iter_ctx, board_4, rnr_p);
    Some(res)
}
