/*!
 * Exact Deterministic Vectorized Depth-Limited Flop CFR+ Solver.
 *
 * Compresses Flop ranges into `(base_bucket, score)` quantile buckets (`<= 10`, with
 * Hero's exact hand preserved in slot 0), evaluates `<= 6..8` stratified Turn runouts
 * each averaged over 4 stratified River cards with 52-card blocker compatibility matrices
 * and Pluribus-style Turn/River continuation leaves.
 */

use super::exact_cfr::{
    ExactDecisionData, ExactDecisionNode, ExactDriverCfg, ExactStep, ExactSweepCfg, ExactTreeArena,
    MAX_EXACT_BUCKETS, OppCfvEvalCtx, SolverWorkspace, eval_decision_opp_cfv_avg,
    eval_exact_decision_avg, eval_fold_avg, eval_fold_opp_cfv, eval_showdown_avg,
    eval_showdown_opp_cfv, eval_turn_leaf_opp_cfv, fill_fold_ev_compat, fill_showdown_ev,
    run_exact_cfr_driver, traverse_chance_branches, traverse_exact_decision,
};
use super::exact_common::{
    ClusteredStreetRanges, EquitySumMats, EvalBucketGrid, ExactSolveParams, ExactSolveResult,
    OppComboTotals, RangeBucket, RunoutBranchMatrix, ScoredCardCombo, StreetDecisionPrepCfg,
    StreetPosteriorSpec, StreetPosteriorWalkCfg, StreetPosteriorWalkCursor,
    accumulate_pairwise_equity_mat, board_leaf_texture, build_clustered_street_ranges,
    build_exact_root_game, build_street_posterior_from_paths, collect_street_decision_transitions,
    count_active_combos, dynamic_street_bucket_cap, eval_bucket_combos_excluding,
    eval_chance_branches_avg, normalize_weighted_equity_mats, prepare_street_decision_node,
    select_stratified_cards,
};
use super::leaf::{build_turn_leaf_payoff_mat, fill_turn_leaf_ev};
use super::reach::{OpponentReachDistribution, SolvedStreetPosterior, StreetActionPosterior};
use super::solver::{OppStreetProfile, SubgameIterContext};
use crate::{
    cfr::abstraction::postflop_equity_bucket,
    game::{
        config::{FOLD, HOLDEM_NUM_ACTIONS, ROUND_FLOP, ROUND_RIVER, ROUND_TURN},
        holdem::{ALL_52_CARDS, Board, Card, DeckRemaining, TexasHoldemGame},
    },
};
use rayon::prelude::*;

const MAX_STRATIFIED_TURNS_D2: usize = 6;
const MAX_STRATIFIED_TURNS_D1: usize = 10;
const RIVERS_PER_TURN: usize = 4;
const FLOP_BOARD_CARDS: usize = 3;

struct FlopRanges {
    hero_buckets: Vec<RangeBucket>,
    opp_buckets: Vec<RangeBucket>,
    hero_bases: Vec<u8>,
    opp_bases: Vec<u8>,
    hero_reach_init: Vec<f64>,
    opp_reach_init: Vec<f64>,
    allin_win_mat: Vec<f32>,
    allin_lose_mat: Vec<f32>,
    allin_compat_mat: Vec<f32>,
    turns: Vec<RunoutBranchMatrix>,
}

enum FlopNode {
    Fold {
        turn_idx: Option<usize>,
        payoffs: [f64; 2],
    },
    AllInShowdown {
        turn_idx: Option<usize>,
        p0_contrib: f64,
        p1_contrib: f64,
    },
    TurnLeaf {
        payoff_p0_mat: Vec<f32>,
        pot: i32,
    },
    ChanceTurn {
        branch_offset: usize,
        branch_len: usize,
        pot: i32,
    },
    Decision {
        turn_idx: Option<usize>,
        data: ExactDecisionData,
    },
}

impl ExactDecisionNode for FlopNode {
    #[inline]
    fn decision(&self) -> Option<&ExactDecisionData> {
        match self {
            FlopNode::Decision { data, .. } => Some(data),
            _ => None,
        }
    }
}

fn representative_turn_base(bucket: &RangeBucket, board_4: [Card; 4], turn_card: Card) -> u8 {
    let mut entries: Vec<(u8, f64)> = Vec::with_capacity(bucket.combos.len());
    let mut total_w = 0.0f64;
    for &(combo, w) in &bucket.combos {
        if combo[0] == turn_card || combo[1] == turn_card || w <= 0.0 {
            continue;
        }
        entries.push((postflop_equity_bucket(&combo, &board_4) as u8, w));
        total_w += w;
    }
    if entries.is_empty() || total_w <= 0.0 {
        return bucket.base_bucket;
    }
    entries.sort_unstable_by_key(|&(base, _)| base);
    let half_w = total_w * 0.5;
    let mut cum_w = 0.0f64;
    for (base, w) in entries {
        cum_w += w;
        if cum_w >= half_w {
            return base;
        }
    }
    bucket.base_bucket
}

fn compute_flop_turn_branch(
    clustered: &ClusteredStreetRanges,
    board_3: [Card; FLOP_BOARD_CARDS],
    all_turns: &[Card],
    turn_card: Card,
    prob_t: f64,
) -> (RunoutBranchMatrix, Vec<f64>) {
    let h_len = clustered.hero_buckets.len();
    let o_len = clustered.opp_buckets.len();
    let mat_len = h_len * o_len;
    let board_4 = [board_3[0], board_3[1], board_3[2], turn_card];
    let rem_rivers: Vec<Card> = all_turns
        .iter()
        .copied()
        .filter(|&c| c != turn_card)
        .collect();
    let selected_rivers = select_stratified_cards(&rem_rivers, &board_4, RIVERS_PER_TURN);
    let mut t_sums = EquitySumMats::zeros(mat_len);
    let mut hero_eval: Vec<Vec<ScoredCardCombo>> = vec![Vec::new(); h_len];
    let mut opp_eval: Vec<Vec<ScoredCardCombo>> = vec![Vec::new(); o_len];
    let mut opp_totals: Vec<OppComboTotals> = Vec::with_capacity(o_len);
    let mut hero_valid = vec![false; h_len];
    let mut opp_valid = vec![false; o_len];

    for &(river_card, prob_r) in &selected_rivers {
        let board_5 = [board_4[0], board_4[1], board_4[2], turn_card, river_card];
        let excluded = [turn_card, river_card];
        for (h, hb) in clustered.hero_buckets.iter().enumerate() {
            hero_valid[h] =
                eval_bucket_combos_excluding(hb, &board_5, &excluded, &mut hero_eval[h]).is_some();
        }
        opp_totals.clear();
        for (o, ob) in clustered.opp_buckets.iter().enumerate() {
            let valid =
                eval_bucket_combos_excluding(ob, &board_5, &excluded, &mut opp_eval[o]).is_some();
            opp_valid[o] = valid;
            opp_totals.push(if valid {
                OppComboTotals::from_combos(&opp_eval[o])
            } else {
                OppComboTotals::from_combos(&[])
            });
        }
        let grid = EvalBucketGrid {
            hero_eval: &hero_eval,
            hero_valid: &hero_valid,
            opp_eval: &opp_eval,
            opp_valid: &opp_valid,
            opp_totals: &opp_totals,
        };
        accumulate_pairwise_equity_mat(&grid, prob_r, &mut t_sums);
    }

    let (win_mat, lose_mat, compat_mat) = normalize_weighted_equity_mats(
        &t_sums.win_sum,
        &t_sums.lose_sum,
        &t_sums.compat_sum,
        &t_sums.w_sum,
    );
    let t_hero_base = clustered
        .hero_buckets
        .iter()
        .map(|hb| representative_turn_base(hb, board_4, turn_card))
        .collect();
    let t_opp_base = clustered
        .opp_buckets
        .iter()
        .map(|ob| representative_turn_base(ob, board_4, turn_card))
        .collect();

    let (board_paired, board_flush_danger) = board_leaf_texture(&board_4);
    (
        RunoutBranchMatrix {
            card: turn_card,
            prob: prob_t,
            win_mat,
            lose_mat,
            compat_mat,
            hero_base: t_hero_base,
            opp_base: t_opp_base,
            board_paired,
            board_flush_danger,
        },
        t_sums.w_sum,
    )
}

fn build_flop_ranges(
    hole: [Card; 2],
    board: &[Card],
    opp_dist: &OpponentReachDistribution,
    hero_dist: &OpponentReachDistribution,
    effective_max_depth: u8,
    max_buckets: usize,
    threads: usize,
) -> Option<FlopRanges> {
    if board.len() != FLOP_BOARD_CARDS {
        return None;
    }
    let board_3: [Card; FLOP_BOARD_CARDS] = [board[0], board[1], board[2]];
    let clustered =
        build_clustered_street_ranges(hole, &board_3, opp_dist, hero_dist, max_buckets)?;

    let all_turns: Vec<Card> = ALL_52_CARDS
        .iter()
        .copied()
        .filter(|c| !hole.contains(c) && !board_3.contains(c))
        .collect();
    let max_turns = if effective_max_depth >= 2 {
        MAX_STRATIFIED_TURNS_D2
    } else {
        MAX_STRATIFIED_TURNS_D1
    };
    let selected_turns = select_stratified_cards(&all_turns, &board_3, max_turns);
    if selected_turns.is_empty() {
        return None;
    }

    let built: Vec<(RunoutBranchMatrix, Vec<f64>)> = if threads > 1 && selected_turns.len() > 1 {
        selected_turns
            .par_iter()
            .map(|&(turn_card, prob_t)| {
                compute_flop_turn_branch(&clustered, board_3, &all_turns, turn_card, prob_t)
            })
            .collect()
    } else {
        selected_turns
            .iter()
            .map(|&(turn_card, prob_t)| {
                compute_flop_turn_branch(&clustered, board_3, &all_turns, turn_card, prob_t)
            })
            .collect()
    };

    let mat_len = clustered.hero_buckets.len() * clustered.opp_buckets.len();
    let mut allin_sums = EquitySumMats::zeros(mat_len);
    let mut turns = Vec::with_capacity(built.len());
    for (branch, w_sum) in built {
        allin_sums.add_weighted_mats(
            branch.prob,
            &branch.win_mat,
            &branch.lose_mat,
            &branch.compat_mat,
            &w_sum,
        );
        turns.push(branch);
    }

    let (allin_win_mat, allin_lose_mat, allin_compat_mat) = allin_sums.normalize();

    Some(FlopRanges {
        hero_buckets: clustered.hero_buckets,
        opp_buckets: clustered.opp_buckets,
        hero_bases: clustered.hero_bases,
        opp_bases: clustered.opp_bases,
        hero_reach_init: clustered.hero_reach_init,
        opp_reach_init: clustered.opp_reach_init,
        allin_win_mat,
        allin_lose_mat,
        allin_compat_mat,
        turns,
    })
}

struct FlopTreeCfg<'a> {
    my_player: usize,
    stack_size: i32,
    ranges: &'a FlopRanges,
    opp_prior_bias: Option<(f64, f64)>,
    opp_profile: Option<OppStreetProfile>,
    blueprint_root_opt: Option<&'a [f64; HOLDEM_NUM_ACTIONS]>,
    max_depth_streets: u8,
}

fn build_flop_node(
    nodes: &mut Vec<FlopNode>,
    arena: &mut ExactTreeArena,
    game: &TexasHoldemGame,
    last_action: Option<u8>,
    turn_idx: Option<usize>,
    cfg: &FlopTreeCfg<'_>,
) -> usize {
    let idx = nodes.len();
    if game.is_terminal() {
        let node = if last_action == Some(FOLD) {
            FlopNode::Fold {
                turn_idx,
                payoffs: game.returns,
            }
        } else {
            FlopNode::AllInShowdown {
                turn_idx,
                p0_contrib: game.contributions[0] as f64,
                p1_contrib: game.contributions[1] as f64,
            }
        };
        nodes.push(node);
        return idx;
    }

    if turn_idx.is_none() && game.round >= ROUND_TURN {
        if game.contributions[0] >= game.stack_size || game.contributions[1] >= game.stack_size {
            nodes.push(FlopNode::AllInShowdown {
                turn_idx: None,
                p0_contrib: game.contributions[0] as f64,
                p1_contrib: game.contributions[1] as f64,
            });
            return idx;
        }
        if cfg.max_depth_streets <= 1 {
            let contribs = (game.contributions[0] as f64, game.contributions[1] as f64);
            let payoff_p0_mat = build_turn_leaf_payoff_mat(
                &cfg.ranges.turns,
                cfg.ranges.hero_buckets.len(),
                cfg.ranges.opp_buckets.len(),
                None,
                contribs,
                cfg.my_player,
                cfg.stack_size,
            );
            nodes.push(FlopNode::TurnLeaf {
                payoff_p0_mat,
                pot: game.contributions[0] + game.contributions[1],
            });
            return idx;
        }
        let trans_pot = game.contributions[0] + game.contributions[1];
        nodes.push(FlopNode::ChanceTurn {
            branch_offset: 0,
            branch_len: 0,
            pot: trans_pot,
        });
        let mut branches = [(0usize, 0.0f64); MAX_STRATIFIED_TURNS_D2];
        let n_turns = cfg.ranges.turns.len().min(MAX_STRATIFIED_TURNS_D2);
        let prefix = [game.board[0], game.board[1], game.board[2]];
        let placeholder_r = cfg.ranges.turns[0].card;
        for (t_idx, st) in cfg.ranges.turns.iter().take(n_turns).enumerate() {
            let mut turn_game = *game;
            turn_game.board = Board::from_slice(&[prefix[0], prefix[1], prefix[2], st.card]);
            turn_game.deck_remaining = DeckRemaining::from_slice(&[placeholder_r]);
            let child = build_flop_node(nodes, arena, &turn_game, None, Some(t_idx), cfg);
            branches[t_idx] = (child, st.prob);
        }
        let (branch_offset, branch_len) = arena.push_chance_branches(&branches[..n_turns]);
        nodes[idx] = FlopNode::ChanceTurn {
            branch_offset,
            branch_len,
            pot: trans_pot,
        };
        return idx;
    }

    if turn_idx.is_some() && game.round >= ROUND_RIVER {
        if game.contributions[0] >= game.stack_size || game.contributions[1] >= game.stack_size {
            nodes.push(FlopNode::AllInShowdown {
                turn_idx,
                p0_contrib: game.contributions[0] as f64,
                p1_contrib: game.contributions[1] as f64,
            });
        } else {
            let contribs = (game.contributions[0] as f64, game.contributions[1] as f64);
            let payoff_p0_mat = build_turn_leaf_payoff_mat(
                &cfg.ranges.turns,
                cfg.ranges.hero_buckets.len(),
                cfg.ranges.opp_buckets.len(),
                turn_idx,
                contribs,
                cfg.my_player,
                cfg.stack_size,
            );
            nodes.push(FlopNode::TurnLeaf {
                payoff_p0_mat,
                pot: game.contributions[0] + game.contributions[1],
            });
        }
        return idx;
    }

    let is_root = idx == 0;
    let (h_bases, o_bases) = match turn_idx {
        Some(t_idx) => (
            cfg.ranges.turns[t_idx].hero_base.as_slice(),
            cfg.ranges.turns[t_idx].opp_base.as_slice(),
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
        turn_idx.is_some(),
        &StreetDecisionPrepCfg {
            my_player: cfg.my_player,
            hero_bases: h_bases,
            opp_bases: o_bases,
            blueprint_root_opt: cfg.blueprint_root_opt,
            opp_prior_bias: cfg.opp_prior_bias,
            opp_profile: cfg.opp_profile,
        },
    ) else {
        nodes.push(FlopNode::AllInShowdown {
            turn_idx,
            p0_contrib: game.contributions[0] as f64,
            p1_contrib: game.contributions[1] as f64,
        });
        return idx;
    };

    nodes.push(FlopNode::Fold {
        turn_idx,
        payoffs: [0.0, 0.0],
    });
    let mut children = [0usize; HOLDEM_NUM_ACTIONS];
    for &a in &prep.legal_buf[..prep.legal_len] {
        let next_game = game.apply_action(a);
        children[a as usize] = build_flop_node(nodes, arena, &next_game, Some(a), turn_idx, cfg);
    }

    nodes[idx] = FlopNode::Decision {
        turn_idx,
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

fn traverse_flop_cfr(
    nodes: &mut [FlopNode],
    arena: &mut ExactTreeArena,
    ranges: &FlopRanges,
    ws: &mut SolverWorkspace,
    depth: usize,
    node_idx: usize,
    cfg: ExactSweepCfg,
) {
    ws.ensure_depth(depth + 1);
    let h_len = ranges.hero_buckets.len();
    let o_len = ranges.opp_buckets.len();

    let t_idx_opt = match &nodes[node_idx] {
        FlopNode::Fold { turn_idx, payoffs } => {
            let compat_mat = match turn_idx {
                Some(ti) => &ranges.turns[*ti].compat_mat,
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
        FlopNode::AllInShowdown {
            turn_idx,
            p0_contrib,
            p1_contrib,
        } => {
            let (win_mat, lose_mat) = match turn_idx {
                Some(ti) => (&ranges.turns[*ti].win_mat, &ranges.turns[*ti].lose_mat),
                None => (&ranges.allin_win_mat, &ranges.allin_lose_mat),
            };
            fill_showdown_ev(
                &mut ws.frames[depth],
                win_mat,
                lose_mat,
                (h_len, o_len),
                (*p0_contrib, *p1_contrib),
                cfg,
            );
            return;
        }
        FlopNode::TurnLeaf { payoff_p0_mat, .. } => {
            fill_turn_leaf_ev(&mut ws.frames[depth], payoff_p0_mat, h_len, o_len, cfg);
            return;
        }
        FlopNode::ChanceTurn {
            branch_offset,
            branch_len,
            ..
        } => {
            let mut branches_buf = [(0usize, 0.0f64); MAX_STRATIFIED_TURNS_D2];
            let n_br = (*branch_len).min(MAX_STRATIFIED_TURNS_D2);
            branches_buf[..n_br]
                .copy_from_slice(&arena.chance_branches[*branch_offset..*branch_offset + n_br]);
            traverse_chance_branches(
                nodes,
                arena,
                ws,
                depth,
                (h_len, o_len),
                &branches_buf[..n_br],
                |n, ar, w, d, c| traverse_flop_cfr(n, ar, ranges, w, d, c, cfg),
            );
            return;
        }
        FlopNode::Decision { turn_idx, .. } => *turn_idx,
    };

    let opp_bases = match t_idx_opt {
        Some(ti) => ranges.turns[ti].opp_base.as_slice(),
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
        |n, ar, w, d, c| traverse_flop_cfr(n, ar, ranges, w, d, c, cfg),
    );
}

fn eval_flop_exact_avg(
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
                eval_flop_opp_cfv_vec(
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

fn collect_flop_street_posterior(
    nodes: &[FlopNode],
    arena: &ExactTreeArena,
    ranges: &FlopRanges,
    iter_ctx: &SubgameIterContext<'_>,
    board_3: [Card; FLOP_BOARD_CARDS],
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
    collect_flop_paths_rec(
        nodes,
        &walk_cfg,
        ranges,
        iter_ctx.stack_size,
        0,
        &cursor,
        &mut paths,
    );
    let root_actions_len = iter_ctx.hist_rounds[(ROUND_FLOP - 1) as usize].len();
    build_street_posterior_from_paths(
        &StreetPosteriorSpec {
            round: ROUND_FLOP,
            my_player: iter_ctx.my_player,
            board: &board_3,
            root_actions_len,
            hero_buckets: &ranges.hero_buckets,
            opp_buckets: &ranges.opp_buckets,
            hero_dist,
            opp_dist: iter_ctx.reach_dist,
        },
        paths,
    )
}

/** Runs exact deterministic vectorized depth-limited PCFR+ on a 3-card Flop subgame. */
pub(super) fn solve_exact_flop(
    iter_ctx: &SubgameIterContext<'_>,
    params: &ExactSolveParams<'_>,
) -> Option<ExactSolveResult> {
    let hero_dist = iter_ctx.hero_reach_opt?;
    let pot = iter_ctx.contributions[0] + iter_ctx.contributions[1];
    let eff_rem =
        (iter_ctx.stack_size - iter_ctx.contributions[0].max(iter_ctx.contributions[1])).max(0);
    let max_buckets = dynamic_street_bucket_cap(
        ROUND_FLOP,
        params.effective_max_depth,
        pot,
        eff_rem,
        count_active_combos(iter_ctx.reach_dist),
    );
    let ranges = build_flop_ranges(
        *iter_ctx.hole,
        iter_ctx.board,
        iter_ctx.reach_dist,
        hero_dist,
        params.effective_max_depth,
        max_buckets,
        params.threads,
    )?;

    let board_3 = [iter_ctx.board[0], iter_ctx.board[1], iter_ctx.board[2]];
    let placeholder_t = ranges.turns[0].card;
    let root_game = build_exact_root_game(
        iter_ctx,
        &board_3,
        &[placeholder_t, placeholder_t],
        ROUND_FLOP,
    );

    let cfg = FlopTreeCfg {
        my_player: iter_ctx.my_player,
        stack_size: iter_ctx.stack_size,
        ranges: &ranges,
        opp_prior_bias: params.opp_prior_bias,
        opp_profile: params.opp_profile,
        blueprint_root_opt: params.blueprint_root_opt,
        max_depth_streets: params.effective_max_depth,
    };
    let mut nodes = Vec::with_capacity(512);
    let mut arena = ExactTreeArena::with_capacity(64_000, 8_192, 256);
    build_flop_node(&mut nodes, &mut arena, &root_game, None, None, &cfg);

    let has_opp_lock = params.opp_prior_bias.is_some()
        || params
            .opp_profile
            .is_some_and(OppStreetProfile::has_significant_deviation);
    let driver_cfg = ExactDriverCfg {
        hero_reach_init: &ranges.hero_reach_init,
        opp_reach_init: &ranges.opp_reach_init,
        my_player: iter_ctx.my_player,
        has_opp_lock,
        use_safe_gadget: params.safe_gadget,
        num_iters: (params.effective_iterations / 16).clamp(48, 128),
        compute_root_evs: params.compute_root_evs,
        initial_opp_alt_ev: None,
        opp_ev_bounds: (-(iter_ctx.stack_size as f64), iter_ctx.stack_size as f64),
    };
    let mut res = run_exact_cfr_driver(
        &mut nodes,
        &mut arena,
        &driver_cfg,
        |n, ar, ws, sweep_cfg| traverse_flop_cfr(n, ar, &ranges, ws, 0, 0, sweep_cfg),
        |n, ar, child_idx| {
            eval_flop_exact_avg(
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
        collect_flop_street_posterior(&nodes, &arena, &ranges, iter_ctx, board_3, has_opp_lock);
    Some(res)
}
