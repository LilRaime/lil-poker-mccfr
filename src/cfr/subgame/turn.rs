/*!
 * Exact Deterministic Vectorized 2-Street Turn+River CFR+ Solver.
 *
 * Compresses Turn ranges into `(base_bucket, score)` quantile buckets (`<= 12`, with
 * Hero's exact hand preserved in slot 0), evaluating `<= 8` stratified River board runouts
 * and stratum-weighted All-In River expectations with blocker-aware compatibility matrices.
 */

use super::exact_cfr::{
    ExactDecisionData, ExactDecisionNode, ExactDriverCfg, ExactStep, ExactSweepCfg, ExactTreeArena,
    SolverWorkspace, eval_exact_decision_avg, eval_fold_avg, eval_showdown_avg,
    fill_fold_ev_compat, fill_showdown_ev, run_exact_cfr_driver, traverse_chance_branches,
    traverse_exact_decision,
};
use super::exact_common::{
    DecisionNodeInitCfg, ExactSolveResult, OppComboTotals, RangeBucket, ScoredCardCombo,
    build_clustered_street_ranges, build_exact_root_game, card_id, filter_street_tree_actions_buf,
    normalize_weighted_equity_mats, pairwise_sorted_win_lose_compat_with_totals,
    push_decision_node_tables, select_stratified_cards,
};
use super::reach::OpponentReachDistribution;
use super::solver::{OppStreetProfile, SubgameIterContext};
use crate::{
    cfr::abstraction::postflop_equity_bucket_with_score,
    game::{
        config::{FOLD, HOLDEM_NUM_ACTIONS, NUM_COMMUNITY_CARDS, ROUND_RIVER, ROUND_TURN},
        holdem::{ALL_52_CARDS, Board, Card, DeckRemaining, TexasHoldemGame, evaluate_7cards},
    },
};

const MAX_TURN_BUCKETS: usize = 12;
const MAX_STRATIFIED_RIVERS: usize = 6;
const TURN_BOARD_CARDS: usize = 4;

struct RiverMatrix {
    card: Card,
    prob: f64,
    win_mat: Vec<f64>,
    lose_mat: Vec<f64>,
    compat_mat: Vec<f64>,
    hero_base: Vec<u8>,
    opp_base: Vec<u8>,
}

struct TurnRanges {
    hero_buckets: Vec<RangeBucket>,
    opp_buckets: Vec<RangeBucket>,
    hero_bases: Vec<u8>,
    opp_bases: Vec<u8>,
    hero_reach_init: Vec<f64>,
    opp_reach_init: Vec<f64>,
    allin_win_mat: Vec<f64>,
    allin_lose_mat: Vec<f64>,
    allin_compat_mat: Vec<f64>,
    rivers: Vec<RiverMatrix>,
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

fn eval_bucket_for_river(
    bucket: &RangeBucket,
    board_5: &[Card; NUM_COMMUNITY_CARDS],
    river_card: Card,
    out_combos: &mut Vec<ScoredCardCombo>,
) -> Option<u8> {
    out_combos.clear();

    let mut best_w = -1.0f64;
    let mut best_score = 0u64;
    let mut best_combo = bucket.combos[0].0;
    let mut sum_w = 0.0f64;

    for &(combo, w) in &bucket.combos {
        if combo[0] == river_card || combo[1] == river_card {
            continue;
        }
        let score = evaluate_7cards(&combo, board_5);
        out_combos.push((score, card_id(combo[0]), card_id(combo[1]), w));
        sum_w += w;
        if w > best_w {
            best_w = w;
            best_score = score;
            best_combo = combo;
        }
    }
    if sum_w <= 1e-15 {
        return None;
    }

    out_combos.sort_unstable_by_key(|&(score, _, _, _)| score);
    let inv = 1.0 / sum_w;
    for c in out_combos.iter_mut() {
        c.3 *= inv;
    }

    Some(postflop_equity_bucket_with_score(&best_combo, board_5, best_score) as u8)
}

fn build_turn_ranges(
    hole: [Card; 2],
    board: &[Card],
    opp_dist: &OpponentReachDistribution,
    hero_dist: &OpponentReachDistribution,
) -> Option<TurnRanges> {
    if board.len() != TURN_BOARD_CARDS {
        return None;
    }
    let board_4: [Card; TURN_BOARD_CARDS] = [board[0], board[1], board[2], board[3]];
    let clustered =
        build_clustered_street_ranges(hole, &board_4, opp_dist, hero_dist, MAX_TURN_BUCKETS)?;

    let all_rivers: Vec<Card> = ALL_52_CARDS
        .iter()
        .copied()
        .filter(|c| !hole.contains(c) && !board_4.contains(c))
        .collect();
    let selected = select_stratified_cards(&all_rivers, &board_4, MAX_STRATIFIED_RIVERS);
    if selected.is_empty() {
        return None;
    }

    let h_len = clustered.hero_buckets.len();
    let o_len = clustered.opp_buckets.len();
    let mat_len = h_len * o_len;
    let mut allin_win_sum = vec![0.0f64; mat_len];
    let mut allin_lose_sum = vec![0.0f64; mat_len];
    let mut allin_compat_sum = vec![0.0f64; mat_len];
    let mut allin_w_sum = vec![0.0f64; mat_len];

    let mut rivers = Vec::with_capacity(selected.len());
    let mut hero_eval: Vec<Vec<ScoredCardCombo>> = vec![Vec::new(); h_len];
    let mut opp_eval: Vec<Vec<ScoredCardCombo>> = vec![Vec::new(); o_len];
    let mut opp_totals: Vec<OppComboTotals> = Vec::with_capacity(o_len);
    let mut opp_valid = vec![false; o_len];
    let mut hero_valid = vec![false; h_len];

    for &(river_card, prob) in &selected {
        let board_5 = [board_4[0], board_4[1], board_4[2], board_4[3], river_card];

        let mut r_hero_base = vec![0u8; h_len];
        let mut r_opp_base = vec![0u8; o_len];
        opp_totals.clear();
        for (h, hb) in clustered.hero_buckets.iter().enumerate() {
            if let Some(b) = eval_bucket_for_river(hb, &board_5, river_card, &mut hero_eval[h]) {
                hero_valid[h] = true;
                r_hero_base[h] = b;
            } else {
                hero_valid[h] = false;
            }
        }
        for (o, ob) in clustered.opp_buckets.iter().enumerate() {
            if let Some(b) = eval_bucket_for_river(ob, &board_5, river_card, &mut opp_eval[o]) {
                opp_valid[o] = true;
                r_opp_base[o] = b;
                opp_totals.push(OppComboTotals::from_combos(&opp_eval[o]));
            } else {
                opp_valid[o] = false;
                opp_totals.push(OppComboTotals::from_combos(&[]));
            }
        }

        let mut s_win = vec![0.5f64; mat_len];
        let mut s_lose = vec![0.5f64; mat_len];
        let mut s_compat = vec![1.0f64; mat_len];

        for h in 0..h_len {
            if !hero_valid[h] {
                continue;
            }
            for o in 0..o_len {
                if !opp_valid[o] {
                    continue;
                }
                let (win_c, lose_c, compat_c) = pairwise_sorted_win_lose_compat_with_totals(
                    &hero_eval[h],
                    &opp_eval[o],
                    &opp_totals[o],
                );
                let cell = h * o_len + o;
                s_win[cell] = win_c;
                s_lose[cell] = lose_c;
                s_compat[cell] = compat_c;
                allin_win_sum[cell] += prob * win_c;
                allin_lose_sum[cell] += prob * lose_c;
                allin_compat_sum[cell] += prob * compat_c;
                allin_w_sum[cell] += prob;
            }
        }

        rivers.push(RiverMatrix {
            card: river_card,
            prob,
            win_mat: s_win,
            lose_mat: s_lose,
            compat_mat: s_compat,
            hero_base: r_hero_base,
            opp_base: r_opp_base,
        });
    }

    let (allin_win_mat, allin_lose_mat, allin_compat_mat) = normalize_weighted_equity_mats(
        &allin_win_sum,
        &allin_lose_sum,
        &allin_compat_sum,
        &allin_w_sum,
    );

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
        nodes.push(TurnNode::ChanceRiver {
            branch_offset: 0,
            branch_len: 0,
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
        };
        return idx;
    }

    let is_root = idx == 0;
    let cur_p = game.current_player();
    let mut legal_buf = [0u8; HOLDEM_NUM_ACTIONS];
    let legal_len =
        filter_street_tree_actions_buf(game, cur_p, is_root, river_idx.is_some(), &mut legal_buf);
    if legal_len == 0 {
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
    }

    let legal = &legal_buf[..legal_len];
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
    let tables = push_decision_node_tables(
        arena,
        game,
        &DecisionNodeInitCfg {
            cur_p,
            my_player: cfg.my_player,
            is_root,
            legal,
            hero_bases: h_bases,
            opp_bases: o_bases,
            blueprint_root_opt: cfg.blueprint_root_opt,
            opp_prior_bias: cfg.opp_prior_bias,
            opp_profile: cfg.opp_profile,
        },
    );

    nodes.push(TurnNode::Fold {
        river_idx,
        payoffs: [0.0, 0.0],
    });
    let mut children = [0usize; HOLDEM_NUM_ACTIONS];
    for &a in legal {
        let next_game = game.apply_action(a);
        children[a as usize] = build_turn_node(nodes, arena, &next_game, Some(a), river_idx, cfg);
    }

    let opp = 1 - cur_p;
    let facing_bet = game.contributions[opp] > game.contributions[cur_p];
    nodes[idx] = TurnNode::Decision {
        river_idx,
        data: ExactDecisionData::new(cur_p, facing_bet, legal_buf, legal_len, children, tables),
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
        } => {
            let mut ev = 0.0f64;
            for &(child_idx, prob) in
                &arena.chance_branches[*branch_offset..*branch_offset + *branch_len]
            {
                ev += prob
                    * eval_turn_exact_avg(
                        nodes,
                        arena,
                        ranges,
                        child_idx,
                        opp_reach,
                        my_player,
                        has_opp_lock,
                    );
            }
            ev
        }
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

/** Runs exact deterministic vectorized 2-street CFR+ on a 4-card Turn subgame. */
pub(super) fn solve_exact_turn(
    iter_ctx: &SubgameIterContext<'_>,
    opp_prior_bias: Option<(f64, f64)>,
    opp_profile: Option<OppStreetProfile>,
    blueprint_root_opt: Option<&[f64; HOLDEM_NUM_ACTIONS]>,
    max_depth_streets: u8,
    effective_iterations: usize,
    compute_root_evs: bool,
) -> Option<ExactSolveResult> {
    let hero_dist = iter_ctx.hero_reach_opt?;
    let ranges = build_turn_ranges(
        *iter_ctx.hole,
        iter_ctx.board,
        iter_ctx.reach_dist,
        hero_dist,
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
        opp_prior_bias,
        opp_profile,
        blueprint_root_opt,
        max_depth_streets,
    };
    let mut nodes = Vec::with_capacity(512);
    let mut arena = ExactTreeArena::with_capacity(200_000, 16_384, 512);
    build_turn_node(&mut nodes, &mut arena, &root_game, None, None, &cfg);

    let has_opp_lock = opp_prior_bias.is_some() || opp_profile.is_some();
    let driver_cfg = ExactDriverCfg {
        hero_reach_init: &ranges.hero_reach_init,
        opp_reach_init: &ranges.opp_reach_init,
        my_player: iter_ctx.my_player,
        has_opp_lock,
        num_iters: (effective_iterations / 16).clamp(48, 96),
        compute_root_evs,
    };
    run_exact_cfr_driver(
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
    )
}
