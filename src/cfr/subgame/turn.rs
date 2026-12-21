/*!
 * Exact Deterministic Vectorized 2-Street Turn+River CFR+ Solver.
 *
 * Compresses Turn ranges into `(base_bucket, score)` quantile buckets (`<= 12`, with
 * Hero's exact hand preserved in slot 0), evaluating `<= 8` stratified River board runouts
 * and stratum-weighted All-In River expectations with blocker-aware compatibility matrices.
 */

use super::exact_cfr::{
    ExactDecisionData, ExactDecisionNode, ExactDriverCfg, ExactStep, ExactSweepCfg, ExactTreeArena,
    MAX_EXACT_BUCKETS, OppCfvEvalCtx, SolverWorkspace, eval_decision_opp_cfv_avg,
    eval_decision_pairwise_p0_ev_mat, eval_exact_decision_avg, eval_fold_avg, eval_fold_opp_cfv,
    eval_showdown_avg, eval_showdown_opp_cfv, fill_fold_ev_compat, fill_showdown_ev,
    run_exact_cfr_driver, traverse_chance_branches, traverse_exact_decision,
};
use super::exact_common::{
    ClusteredStreetRanges, EquitySumMats, EvalBucketGrid, ExactSolveParams, ExactSolveResult,
    OppComboTotals, RangeBucket, RunoutBranchMatrix, ScoredCardCombo, StreetDecisionPrepCfg,
    StreetPosteriorSpec, StreetPosteriorWalkCfg, StreetPosteriorWalkCursor,
    accum_valid_runout_into_sums, board_leaf_texture, build_clustered_street_ranges,
    build_exact_root_game, build_street_posterior_from_paths, collect_street_decision_transitions,
    compute_runout_equity_mats, count_active_combos, dynamic_street_bucket_cap,
    eval_bucket_combos_excluding, eval_chance_branches_avg, prepare_street_decision_node,
    project_cfv_to_range_buckets, select_stratified_cards,
};
use super::reach::{OpponentReachDistribution, SolvedStreetPosterior, StreetActionPosterior};
use super::solver::{OppStreetProfile, SubgameIterContext};
use crate::{
    cfr::abstraction::postflop_equity_bucket_with_score,
    game::{
        config::{FOLD, HOLDEM_NUM_ACTIONS, ROUND_RIVER, ROUND_TURN},
        holdem::{ALL_52_CARDS, Board, Card, DeckRemaining, TexasHoldemGame},
    },
};
use rayon::prelude::*;

const MAX_STRATIFIED_RIVERS: usize = 8;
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
    let (board_paired, board_flush_danger) = board_leaf_texture(&board_5);
    (
        RunoutBranchMatrix {
            card: river_card,
            prob,
            win_mat: s_win,
            lose_mat: s_lose,
            compat_mat: s_compat,
            hero_base: r_hero_base,
            opp_base: r_opp_base,
            board_paired,
            board_flush_danger,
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
    let selected = select_stratified_cards(&all_rivers, &board_4, MAX_STRATIFIED_RIVERS);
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
                cfg.is_hero_sweep,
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

fn eval_turn_exact_avg(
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
        if cursor.cur_len > 0 {
            let h_len = ranges.hero_buckets.len();
            let o_len = ranges.opp_buckets.len();
            let mut h_cond = [0.0f64; MAX_EXACT_BUCKETS];
            let mut hero_mass = 0.0f64;
            for h in 0..h_len {
                let w = ranges.hero_reach_init[h] * cursor.hero_mults[h];
                h_cond[h] = w;
                hero_mass += w;
            }
            let opp_cfvs = if hero_mass > 1e-12 {
                let inv = 1.0 / hero_mass;
                for w in &mut h_cond[..h_len] {
                    *w *= inv;
                }
                let mut buf = [0.0f64; MAX_EXACT_BUCKETS];
                let eval_ctx = OppCfvEvalCtx {
                    arena: walk_cfg.arena,
                    opp_bases: &ranges.opp_bases,
                    o_len,
                    my_player: walk_cfg.my_player,
                    has_opp_lock: walk_cfg.has_opp_lock,
                };
                eval_turn_opp_cfv_vec(
                    nodes,
                    ranges,
                    node_idx,
                    &h_cond[..h_len],
                    &eval_ctx,
                    &mut buf,
                );
                buf[..o_len].to_vec()
            } else {
                Vec::new()
            };
            out_paths.push(StreetActionPosterior {
                suffix: cursor.cur_suffix,
                suffix_len: cursor.cur_len as u8,
                hero_mults: cursor.hero_mults.to_vec(),
                opp_mults: cursor.opp_mults.to_vec(),
                opp_cfvs,
                transition_pot,
                transition_stack: stack_size,
            });
        }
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

fn collect_turn_street_posterior(
    nodes: &[TurnNode],
    arena: &ExactTreeArena,
    ranges: &TurnRanges,
    iter_ctx: &SubgameIterContext<'_>,
    board_4: [Card; TURN_BOARD_CARDS],
    has_opp_lock: bool,
) -> Option<SolvedStreetPosterior> {
    let hero_dist = iter_ctx.hero_reach_opt?;
    let walk_cfg = StreetPosteriorWalkCfg {
        arena,
        opp_bases: &ranges.opp_bases,
        my_player: iter_ctx.my_player,
        has_opp_lock,
    };
    let init_hero = vec![1.0f64; ranges.hero_buckets.len()];
    let init_opp = vec![1.0f64; ranges.opp_buckets.len()];
    let cursor = StreetPosteriorWalkCursor {
        cur_suffix: [0; 4],
        cur_len: 0,
        hero_mults: &init_hero,
        opp_mults: &init_opp,
    };
    let mut paths = Vec::new();
    collect_turn_paths_rec(
        nodes,
        &walk_cfg,
        ranges,
        iter_ctx.stack_size,
        0,
        &cursor,
        &mut paths,
    );
    let root_actions_len = iter_ctx.hist_rounds[(ROUND_TURN - 1) as usize].len();
    build_street_posterior_from_paths(
        &StreetPosteriorSpec {
            round: ROUND_TURN,
            my_player: iter_ctx.my_player,
            board: &board_4,
            root_actions_len,
            hero_buckets: &ranges.hero_buckets,
            opp_buckets: &ranges.opp_buckets,
            hero_dist,
            opp_dist: iter_ctx.reach_dist,
        },
        paths,
    )
}

/** Runs exact deterministic vectorized 2-street PCFR+ on a 4-card Turn subgame. */
pub(super) fn solve_exact_turn(
    iter_ctx: &SubgameIterContext<'_>,
    params: &ExactSolveParams<'_>,
) -> Option<ExactSolveResult> {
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
    let ranges = build_turn_ranges(
        *iter_ctx.hole,
        iter_ctx.board,
        iter_ctx.reach_dist,
        hero_dist,
        max_buckets,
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

    let has_opp_lock = params.opp_prior_bias.is_some()
        || params
            .opp_profile
            .is_some_and(OppStreetProfile::has_significant_deviation);
    let prior_opp_alt_ev = params
        .prior_opp_cfv
        .and_then(|c| project_cfv_to_range_buckets(c, &ranges.opp_buckets));
    let driver_cfg = ExactDriverCfg {
        hero_reach_init: &ranges.hero_reach_init,
        opp_reach_init: &ranges.opp_reach_init,
        my_player: iter_ctx.my_player,
        has_opp_lock,
        use_safe_gadget: params.safe_gadget,
        num_iters: (params.effective_iterations / 16).clamp(48, 104),
        compute_root_evs: params.compute_root_evs,
        initial_opp_alt_ev: prior_opp_alt_ev.as_deref(),
        opp_ev_bounds: (-(iter_ctx.stack_size as f64), iter_ctx.stack_size as f64),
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
                &ranges.opp_reach_init,
                iter_ctx.my_player,
                has_opp_lock,
            )
        },
    )?;
    res.solved_posterior =
        collect_turn_street_posterior(&nodes, &arena, &ranges, iter_ctx, board_4, has_opp_lock);
    Some(res)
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
pub(super) fn solve_turn_leaf_samples(
    req: &super::leaf_training::LeafSpotSolveReq<'_>,
) -> Vec<super::leaf_net::LeafTrainingSample> {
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
    let driver_cfg = ExactDriverCfg {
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
            super::leaf_training::push_leaf_cell_sample(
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
