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
use super::leaf::{build_turn_leaf_payoff_mat, fill_turn_leaf_ev};
use super::reach::OpponentReachDistribution;
use super::solver::{OppStreetProfile, SubgameIterContext};
use crate::{
    cfr::abstraction::postflop_equity_bucket,
    game::{
        config::{
            FOLD, HOLDEM_NUM_ACTIONS, NUM_COMMUNITY_CARDS, ROUND_FLOP, ROUND_RIVER, ROUND_TURN,
        },
        holdem::{ALL_52_CARDS, Board, Card, DeckRemaining, TexasHoldemGame, evaluate_7cards},
    },
};

const MAX_FLOP_BUCKETS: usize = 12;
const MAX_STRATIFIED_TURNS_D2: usize = 5;
const MAX_STRATIFIED_TURNS_D1: usize = 8;
const RIVERS_PER_TURN: usize = 4;
const FLOP_BOARD_CARDS: usize = 3;

pub(super) struct TurnBranchMatrix {
    pub(super) card: Card,
    pub(super) prob: f64,
    pub(super) win_mat: Vec<f64>,
    pub(super) lose_mat: Vec<f64>,
    pub(super) compat_mat: Vec<f64>,
    pub(super) hero_base: Vec<u8>,
    pub(super) opp_base: Vec<u8>,
}

struct FlopRanges {
    hero_buckets: Vec<RangeBucket>,
    opp_buckets: Vec<RangeBucket>,
    hero_bases: Vec<u8>,
    opp_bases: Vec<u8>,
    hero_reach_init: Vec<f64>,
    opp_reach_init: Vec<f64>,
    allin_win_mat: Vec<f64>,
    allin_lose_mat: Vec<f64>,
    allin_compat_mat: Vec<f64>,
    turns: Vec<TurnBranchMatrix>,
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
        payoff_p0_mat: Vec<f64>,
    },
    ChanceTurn {
        branch_offset: usize,
        branch_len: usize,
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
    let mut best_w = -1.0f64;
    let mut best_combo = bucket.combos[0].0;
    for &(combo, w) in &bucket.combos {
        if combo[0] == turn_card || combo[1] == turn_card {
            continue;
        }
        if w > best_w {
            best_w = w;
            best_combo = combo;
        }
    }
    if best_w > 0.0 {
        postflop_equity_bucket(&best_combo, &board_4) as u8
    } else {
        bucket.base_bucket
    }
}

fn eval_flop_bucket_on_river(
    bucket: &RangeBucket,
    board_5: &[Card; NUM_COMMUNITY_CARDS],
    turn_card: Card,
    river_card: Card,
    out_combos: &mut Vec<ScoredCardCombo>,
) -> bool {
    out_combos.clear();
    let mut sum_w = 0.0f64;
    for &(combo, w) in &bucket.combos {
        if combo[0] == turn_card
            || combo[1] == turn_card
            || combo[0] == river_card
            || combo[1] == river_card
        {
            continue;
        }
        let score = evaluate_7cards(&combo, board_5);
        out_combos.push((score, card_id(combo[0]), card_id(combo[1]), w));
        sum_w += w;
    }
    if sum_w <= 1e-15 {
        return false;
    }
    out_combos.sort_unstable_by_key(|&(score, _, _, _)| score);
    let inv = 1.0 / sum_w;
    for c in out_combos.iter_mut() {
        c.3 *= inv;
    }
    true
}

fn build_flop_ranges(
    hole: [Card; 2],
    board: &[Card],
    opp_dist: &OpponentReachDistribution,
    hero_dist: &OpponentReachDistribution,
    effective_max_depth: u8,
) -> Option<FlopRanges> {
    if board.len() != FLOP_BOARD_CARDS {
        return None;
    }
    let board_3: [Card; FLOP_BOARD_CARDS] = [board[0], board[1], board[2]];
    let clustered =
        build_clustered_street_ranges(hole, &board_3, opp_dist, hero_dist, MAX_FLOP_BUCKETS)?;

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

    let h_len = clustered.hero_buckets.len();
    let o_len = clustered.opp_buckets.len();
    let mat_len = h_len * o_len;
    let mut allin_win_sum = vec![0.0f64; mat_len];
    let mut allin_lose_sum = vec![0.0f64; mat_len];
    let mut allin_compat_sum = vec![0.0f64; mat_len];
    let mut allin_w_sum = vec![0.0f64; mat_len];

    let mut hero_eval: Vec<Vec<ScoredCardCombo>> = vec![Vec::new(); h_len];
    let mut opp_eval: Vec<Vec<ScoredCardCombo>> = vec![Vec::new(); o_len];
    let mut opp_totals: Vec<OppComboTotals> = Vec::with_capacity(o_len);
    let mut hero_valid = vec![false; h_len];
    let mut opp_valid = vec![false; o_len];
    let mut turns = Vec::with_capacity(selected_turns.len());
    let mut rem_rivers = Vec::with_capacity(all_turns.len());

    for &(turn_card, prob_t) in &selected_turns {
        let board_4 = [board_3[0], board_3[1], board_3[2], turn_card];
        rem_rivers.clear();
        for &c in &all_turns {
            if c != turn_card {
                rem_rivers.push(c);
            }
        }
        let selected_rivers = select_stratified_cards(&rem_rivers, &board_4, RIVERS_PER_TURN);
        let mut t_win_sum = vec![0.0f64; mat_len];
        let mut t_lose_sum = vec![0.0f64; mat_len];
        let mut t_compat_sum = vec![0.0f64; mat_len];
        let mut t_w_sum = vec![0.0f64; mat_len];

        for &(river_card, prob_r) in &selected_rivers {
            let board_5 = [board_4[0], board_4[1], board_4[2], turn_card, river_card];
            for (h, hb) in clustered.hero_buckets.iter().enumerate() {
                hero_valid[h] = eval_flop_bucket_on_river(
                    hb,
                    &board_5,
                    turn_card,
                    river_card,
                    &mut hero_eval[h],
                );
            }
            opp_totals.clear();
            for (o, ob) in clustered.opp_buckets.iter().enumerate() {
                let valid = eval_flop_bucket_on_river(
                    ob,
                    &board_5,
                    turn_card,
                    river_card,
                    &mut opp_eval[o],
                );
                opp_valid[o] = valid;
                opp_totals.push(if valid {
                    OppComboTotals::from_combos(&opp_eval[o])
                } else {
                    OppComboTotals::from_combos(&[])
                });
            }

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
                    t_win_sum[cell] += prob_r * win_c;
                    t_lose_sum[cell] += prob_r * lose_c;
                    t_compat_sum[cell] += prob_r * compat_c;
                    t_w_sum[cell] += prob_r;
                }
            }
        }

        let (win_mat, lose_mat, compat_mat) =
            normalize_weighted_equity_mats(&t_win_sum, &t_lose_sum, &t_compat_sum, &t_w_sum);
        for c in 0..mat_len {
            if t_w_sum[c] > 1e-12 {
                allin_win_sum[c] += prob_t * win_mat[c];
                allin_lose_sum[c] += prob_t * lose_mat[c];
                allin_compat_sum[c] += prob_t * compat_mat[c];
                allin_w_sum[c] += prob_t;
            }
        }

        let mut t_hero_base = Vec::with_capacity(h_len);
        for hb in &clustered.hero_buckets {
            t_hero_base.push(representative_turn_base(hb, board_4, turn_card));
        }
        let mut t_opp_base = Vec::with_capacity(o_len);
        for ob in &clustered.opp_buckets {
            t_opp_base.push(representative_turn_base(ob, board_4, turn_card));
        }

        turns.push(TurnBranchMatrix {
            card: turn_card,
            prob: prob_t,
            win_mat,
            lose_mat,
            compat_mat,
            hero_base: t_hero_base,
            opp_base: t_opp_base,
        });
    }

    let (allin_win_mat, allin_lose_mat, allin_compat_mat) = normalize_weighted_equity_mats(
        &allin_win_sum,
        &allin_lose_sum,
        &allin_compat_sum,
        &allin_w_sum,
    );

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
            nodes.push(FlopNode::TurnLeaf { payoff_p0_mat });
            return idx;
        }
        nodes.push(FlopNode::ChanceTurn {
            branch_offset: 0,
            branch_len: 0,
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
            nodes.push(FlopNode::TurnLeaf { payoff_p0_mat });
        }
        return idx;
    }

    let is_root = idx == 0;
    let cur_p = game.current_player();
    let mut legal_buf = [0u8; HOLDEM_NUM_ACTIONS];
    let legal_len =
        filter_street_tree_actions_buf(game, cur_p, is_root, turn_idx.is_some(), &mut legal_buf);
    if legal_len == 0 {
        nodes.push(FlopNode::AllInShowdown {
            turn_idx,
            p0_contrib: game.contributions[0] as f64,
            p1_contrib: game.contributions[1] as f64,
        });
        return idx;
    }

    let legal = &legal_buf[..legal_len];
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

    nodes.push(FlopNode::Fold {
        turn_idx,
        payoffs: [0.0, 0.0],
    });
    let mut children = [0usize; HOLDEM_NUM_ACTIONS];
    for &a in legal {
        let next_game = game.apply_action(a);
        children[a as usize] = build_flop_node(nodes, arena, &next_game, Some(a), turn_idx, cfg);
    }

    let opp = 1 - cur_p;
    let facing_bet = game.contributions[opp] > game.contributions[cur_p];
    nodes[idx] = FlopNode::Decision {
        turn_idx,
        data: ExactDecisionData::new(cur_p, facing_bet, legal_buf, legal_len, children, tables),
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
        FlopNode::TurnLeaf { payoff_p0_mat } => {
            fill_turn_leaf_ev(&mut ws.frames[depth], payoff_p0_mat, h_len, o_len, cfg);
            return;
        }
        FlopNode::ChanceTurn {
            branch_offset,
            branch_len,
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
        FlopNode::TurnLeaf { payoff_p0_mat } => {
            let sign = if my_player == 0 { 1.0 } else { -1.0 };
            let mut ev = 0.0f64;
            for (o, &ow) in opp_reach.iter().enumerate() {
                ev += ow * payoff_p0_mat[o];
            }
            sign * ev
        }
        FlopNode::ChanceTurn {
            branch_offset,
            branch_len,
        } => {
            let mut ev = 0.0f64;
            for &(child_idx, prob) in
                &arena.chance_branches[*branch_offset..*branch_offset + *branch_len]
            {
                ev += prob
                    * eval_flop_exact_avg(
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

/** Runs exact deterministic vectorized depth-limited CFR+ on a 3-card Flop subgame. */
pub(super) fn solve_exact_flop(
    iter_ctx: &SubgameIterContext<'_>,
    opp_prior_bias: Option<(f64, f64)>,
    opp_profile: Option<OppStreetProfile>,
    blueprint_root_opt: Option<&[f64; HOLDEM_NUM_ACTIONS]>,
    effective_max_depth: u8,
    effective_iterations: usize,
    compute_root_evs: bool,
) -> Option<ExactSolveResult> {
    let hero_dist = iter_ctx.hero_reach_opt?;
    let ranges = build_flop_ranges(
        *iter_ctx.hole,
        iter_ctx.board,
        iter_ctx.reach_dist,
        hero_dist,
        effective_max_depth,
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
        opp_prior_bias,
        opp_profile,
        blueprint_root_opt,
        max_depth_streets: effective_max_depth,
    };
    let mut nodes = Vec::with_capacity(512);
    let mut arena = ExactTreeArena::with_capacity(64_000, 8_192, 256);
    build_flop_node(&mut nodes, &mut arena, &root_game, None, None, &cfg);

    let has_opp_lock = opp_prior_bias.is_some() || opp_profile.is_some();
    let driver_cfg = ExactDriverCfg {
        hero_reach_init: &ranges.hero_reach_init,
        opp_reach_init: &ranges.opp_reach_init,
        my_player: iter_ctx.my_player,
        has_opp_lock,
        num_iters: (effective_iterations / 16).clamp(48, 140),
        compute_root_evs,
    };
    run_exact_cfr_driver(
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
    )
}
