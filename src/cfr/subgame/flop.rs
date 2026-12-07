/*!
 * Exact Deterministic Vectorized Depth-Limited Flop CFR+ Solver.
 *
 * Compresses Flop ranges into `(base_bucket, score)` quantile buckets (`<= 10`, with
 * Hero's exact hand preserved in slot 0), evaluates `<= 6..8` stratified Turn runouts
 * each averaged over 4 stratified River cards with 52-card blocker compatibility matrices
 * and Pluribus-style Turn/River continuation leaves.
 */

use super::exact_common::{
    DecisionNodeInitCfg, DepthFrame, ExactSolveResult, ScoredCardCombo, SolverWorkspace, card_id,
    cfr_plus_decision_update, fill_fold_ev_compat, init_decision_node_tables, normalize_avg_legal,
    pairwise_sorted_win_lose_compat, push_unique_action, regret_match_legal, same_hole_cards,
    select_stratified_cards,
};
use super::leaf::leaf_policy_propensities;
use super::reach::OpponentReachDistribution;
use super::solver::{OppStreetProfile, SubgameIterContext};
use super::traversal::{apply_opponent_node_lock_weights, filter_subgame_legal_actions_buf};
use crate::{
    cfr::abstraction::{
        BUCKET_STRONG_DRAW_MIN, BUCKET_WEAK_PAIR_MIN, postflop_equity_bucket,
        postflop_equity_bucket_with_score,
    },
    game::{
        config::{
            CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, NUM_COMMUNITY_CARDS, RAISE_HALF_POT, RAISE_MIN,
            RAISE_THIRD_POT, ROUND_FLOP, ROUND_RIVER, ROUND_TURN,
        },
        holdem::{ALL_52_CARDS, Board, Card, DeckRemaining, TexasHoldemGame, evaluate_7cards},
    },
};

const MAX_FLOP_BUCKETS: usize = 10;
const MAX_STRATIFIED_TURNS_D2: usize = 4;
const MAX_STRATIFIED_TURNS_D1: usize = 6;
const RIVERS_PER_TURN: usize = 3;
const FLOP_BOARD_CARDS: usize = 3;

struct FlopBucket {
    base_bucket: u8,
    combos: Vec<([Card; 2], f64)>,
}

struct TurnBranchMatrix {
    card: Card,
    prob: f64,
    win_mat: Vec<f64>,
    lose_mat: Vec<f64>,
    compat_mat: Vec<f64>,
    hero_base: Vec<u8>,
    opp_base: Vec<u8>,
}

struct FlopRanges {
    hero_buckets: Vec<FlopBucket>,
    opp_buckets: Vec<FlopBucket>,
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
        branches: Vec<(usize, f64)>,
    },
    Decision {
        player: usize,
        facing_bet: bool,
        turn_idx: Option<usize>,
        legal: [u8; HOLDEM_NUM_ACTIONS],
        legal_len: usize,
        children: [usize; HOLDEM_NUM_ACTIONS],
        regrets: Vec<[f64; HOLDEM_NUM_ACTIONS]>,
        strat_sums: Vec<[f64; HOLDEM_NUM_ACTIONS]>,
        opp_locks: Vec<(f64, f64)>,
    },
}

#[derive(Clone, Copy)]
struct FlopSweepCfg {
    player: usize,
    is_hero_sweep: bool,
    has_opp_lock: bool,
    strat_w: f64,
}

fn finalize_flop_bucket(group: &[(u8, u64, [Card; 2], f64)]) -> (FlopBucket, f64) {
    let mut combos = Vec::with_capacity(group.len());
    let mut best_base = group[0].0;
    let mut best_w = -1.0f64;
    let mut total_w = 0.0f64;
    for &(base, _, combo, w) in group {
        combos.push((combo, w));
        total_w += w;
        if w > best_w {
            best_w = w;
            best_base = base;
        }
    }
    let inv = if total_w > 1e-15 { 1.0 / total_w } else { 0.0 };
    for (_, w) in &mut combos {
        *w *= inv;
    }
    (
        FlopBucket {
            base_bucket: best_base,
            combos,
        },
        total_w,
    )
}

fn cluster_flop_quantiles(
    mut entries: Vec<(u8, u64, [Card; 2], f64)>,
) -> (Vec<FlopBucket>, Vec<f64>) {
    if entries.is_empty() {
        return (Vec::new(), Vec::new());
    }
    entries.sort_unstable_by_key(|&(base, score, _, _)| (base, score));

    let total_w: f64 = entries.iter().map(|e| e.3).sum();
    let target_w = (total_w / MAX_FLOP_BUCKETS as f64).max(1e-15);
    let mut buckets = Vec::with_capacity(MAX_FLOP_BUCKETS);
    let mut weights = Vec::with_capacity(MAX_FLOP_BUCKETS);

    let mut start = 0usize;
    let mut cur_w = 0.0f64;
    for idx in 0..entries.len() {
        cur_w += entries[idx].3;
        let is_last = idx + 1 == entries.len();
        let next_same_group = !is_last
            && (entries[idx + 1].0, entries[idx + 1].1) == (entries[idx].0, entries[idx].1);
        let can_split = buckets.len() + 1 < MAX_FLOP_BUCKETS;
        if is_last || (!next_same_group && cur_w >= target_w && can_split) {
            let (b, bw) = finalize_flop_bucket(&entries[start..=idx]);
            buckets.push(b);
            weights.push(bw);
            start = idx + 1;
            cur_w = 0.0;
        }
    }
    (buckets, weights)
}

fn representative_turn_base(bucket: &FlopBucket, board_4: [Card; 4], turn_card: Card) -> u8 {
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
    bucket: &FlopBucket,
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

    let mut opp_entries = Vec::with_capacity(opp_dist.combos.len());
    for (&combo, &w) in opp_dist.combos.iter().zip(opp_dist.weights.iter()) {
        if !w.is_finite() || w <= 1e-12 {
            continue;
        }
        let score = evaluate_7cards(&combo, &board_3);
        let base = postflop_equity_bucket_with_score(&combo, &board_3, score) as u8;
        opp_entries.push((base, score, combo, w));
    }
    let (opp_buckets, mut opp_reach_init) = cluster_flop_quantiles(opp_entries);
    let opp_total: f64 = opp_reach_init.iter().sum();
    if opp_buckets.is_empty() || opp_total <= 1e-12 {
        return None;
    }
    let inv_opp = 1.0 / opp_total;
    for w in &mut opp_reach_init {
        *w *= inv_opp;
    }

    let hero_score = evaluate_7cards(&hole, &board_3);
    let hero_base = postflop_equity_bucket_with_score(&hole, &board_3, hero_score) as u8;
    let mut exact_hole_w = 0.0f64;
    let mut hero_entries = Vec::with_capacity(hero_dist.combos.len());
    for (&combo, &w) in hero_dist.combos.iter().zip(hero_dist.weights.iter()) {
        if !w.is_finite() || w <= 1e-12 {
            continue;
        }
        if same_hole_cards(combo, hole) {
            exact_hole_w += w;
            continue;
        }
        let score = evaluate_7cards(&combo, &board_3);
        let base = postflop_equity_bucket_with_score(&combo, &board_3, score) as u8;
        hero_entries.push((base, score, combo, w));
    }
    let (mut other_hero_buckets, other_hero_weights) = cluster_flop_quantiles(hero_entries);
    let mut hero_buckets = Vec::with_capacity(other_hero_buckets.len() + 1);
    let mut hero_reach_init = Vec::with_capacity(other_hero_weights.len() + 1);

    hero_buckets.push(FlopBucket {
        base_bucket: hero_base,
        combos: vec![(hole, 1.0)],
    });
    hero_reach_init.push(exact_hole_w.max(1e-4));
    hero_buckets.append(&mut other_hero_buckets);
    hero_reach_init.extend(other_hero_weights);

    let hero_total: f64 = hero_reach_init.iter().sum();
    let inv_hero = 1.0 / hero_total.max(1e-12);
    for w in &mut hero_reach_init {
        *w *= inv_hero;
    }

    let hero_bases: Vec<u8> = hero_buckets.iter().map(|b| b.base_bucket).collect();
    let opp_bases: Vec<u8> = opp_buckets.iter().map(|b| b.base_bucket).collect();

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

    let h_len = hero_buckets.len();
    let o_len = opp_buckets.len();
    let mat_len = h_len * o_len;
    let mut allin_win_sum = vec![0.0f64; mat_len];
    let mut allin_lose_sum = vec![0.0f64; mat_len];
    let mut allin_compat_sum = vec![0.0f64; mat_len];
    let mut allin_w_sum = vec![0.0f64; mat_len];

    let mut hero_eval: Vec<Vec<ScoredCardCombo>> = vec![Vec::new(); h_len];
    let mut opp_eval: Vec<Vec<ScoredCardCombo>> = vec![Vec::new(); o_len];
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
            for (h, hb) in hero_buckets.iter().enumerate() {
                hero_valid[h] = eval_flop_bucket_on_river(
                    hb,
                    &board_5,
                    turn_card,
                    river_card,
                    &mut hero_eval[h],
                );
            }
            for (o, ob) in opp_buckets.iter().enumerate() {
                opp_valid[o] = eval_flop_bucket_on_river(
                    ob,
                    &board_5,
                    turn_card,
                    river_card,
                    &mut opp_eval[o],
                );
            }

            for h in 0..h_len {
                if !hero_valid[h] {
                    continue;
                }
                for o in 0..o_len {
                    if !opp_valid[o] {
                        continue;
                    }
                    let (win_c, lose_c, compat_c) =
                        pairwise_sorted_win_lose_compat(&hero_eval[h], &opp_eval[o]);
                    let cell = h * o_len + o;
                    t_win_sum[cell] += prob_r * win_c;
                    t_lose_sum[cell] += prob_r * lose_c;
                    t_compat_sum[cell] += prob_r * compat_c;
                    t_w_sum[cell] += prob_r;
                }
            }
        }

        let mut win_mat = vec![0.5f64; mat_len];
        let mut lose_mat = vec![0.5f64; mat_len];
        let mut compat_mat = vec![1.0f64; mat_len];
        for c in 0..mat_len {
            let w_sum = t_w_sum[c];
            if w_sum > 1e-12 {
                let inv = 1.0 / w_sum;
                win_mat[c] = t_win_sum[c] * inv;
                lose_mat[c] = t_lose_sum[c] * inv;
                compat_mat[c] = t_compat_sum[c] * inv;
                allin_win_sum[c] += prob_t * win_mat[c];
                allin_lose_sum[c] += prob_t * lose_mat[c];
                allin_compat_sum[c] += prob_t * compat_mat[c];
                allin_w_sum[c] += prob_t;
            }
        }

        let mut t_hero_base = Vec::with_capacity(h_len);
        for hb in &hero_buckets {
            t_hero_base.push(representative_turn_base(hb, board_4, turn_card));
        }
        let mut t_opp_base = Vec::with_capacity(o_len);
        for ob in &opp_buckets {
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

    let mut allin_win_mat = vec![0.5f64; mat_len];
    let mut allin_lose_mat = vec![0.5f64; mat_len];
    let mut allin_compat_mat = vec![1.0f64; mat_len];
    for c in 0..mat_len {
        let w = allin_w_sum[c];
        if w > 1e-12 {
            let inv = 1.0 / w;
            allin_win_mat[c] = allin_win_sum[c] * inv;
            allin_lose_mat[c] = allin_lose_sum[c] * inv;
            allin_compat_mat[c] = allin_compat_sum[c] * inv;
        }
    }

    Some(FlopRanges {
        hero_buckets,
        opp_buckets,
        hero_bases,
        opp_bases,
        hero_reach_init,
        opp_reach_init,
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

#[inline]
fn filter_flop_tree_actions_buf(
    game: &TexasHoldemGame,
    cur_p: usize,
    is_root: bool,
    in_turn: bool,
    buf: &mut [u8; HOLDEM_NUM_ACTIONS],
) -> usize {
    let raw_len = filter_subgame_legal_actions_buf(game, cur_p, buf);
    if is_root {
        return raw_len;
    }
    let src = *buf;
    let src_slice = &src[..raw_len];
    let mid_raise = if src_slice.contains(&RAISE_THIRD_POT) {
        Some(RAISE_THIRD_POT)
    } else {
        src_slice.iter().copied().find(|&a| a >= RAISE_MIN)
    };
    let half_or_max = if src_slice.contains(&RAISE_HALF_POT) {
        Some(RAISE_HALF_POT)
    } else {
        src_slice.iter().copied().filter(|&a| a >= RAISE_MIN).max()
    };
    let max_raise = src_slice.iter().copied().filter(|&a| a >= RAISE_MIN).max();

    let mut out_len = 0usize;
    if src_slice.contains(&FOLD) {
        push_unique_action(buf, &mut out_len, FOLD);
    }
    if src_slice.contains(&CALL_CHECK) {
        push_unique_action(buf, &mut out_len, CALL_CHECK);
    }

    if in_turn {
        if game.raises_this_round == 0 {
            if let Some(m) = mid_raise {
                push_unique_action(buf, &mut out_len, m);
            }
            if let Some(h) = half_or_max {
                push_unique_action(buf, &mut out_len, h);
            }
        } else if game.raises_this_round == 1
            && let Some(mx) = max_raise
        {
            push_unique_action(buf, &mut out_len, mx);
        }
    } else if game.raises_this_round <= 1 {
        if let Some(m) = mid_raise {
            push_unique_action(buf, &mut out_len, m);
        }
        if let Some(mx) = max_raise {
            push_unique_action(buf, &mut out_len, mx);
        }
    } else if let Some(mx) = max_raise {
        push_unique_action(buf, &mut out_len, mx);
    }
    out_len
}

fn build_flop_node(
    nodes: &mut Vec<FlopNode>,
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
                cfg.ranges,
                None,
                contribs,
                cfg.my_player,
                cfg.stack_size,
            );
            nodes.push(FlopNode::TurnLeaf { payoff_p0_mat });
            return idx;
        }
        nodes.push(FlopNode::ChanceTurn {
            branches: Vec::new(),
        });
        let mut branches = Vec::with_capacity(cfg.ranges.turns.len());
        let prefix = [game.board[0], game.board[1], game.board[2]];
        let placeholder_r = cfg.ranges.turns[0].card;
        for (t_idx, st) in cfg.ranges.turns.iter().enumerate() {
            let mut turn_game = *game;
            turn_game.board = Board::from_slice(&[prefix[0], prefix[1], prefix[2], st.card]);
            turn_game.deck_remaining = DeckRemaining::from_slice(&[placeholder_r]);
            let child = build_flop_node(nodes, &turn_game, None, Some(t_idx), cfg);
            branches.push((child, st.prob));
        }
        nodes[idx] = FlopNode::ChanceTurn { branches };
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
                cfg.ranges,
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
        filter_flop_tree_actions_buf(game, cur_p, is_root, turn_idx.is_some(), &mut legal_buf);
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
    let tables = init_decision_node_tables(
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
        children[a as usize] = build_flop_node(nodes, &next_game, Some(a), turn_idx, cfg);
    }

    let opp = 1 - cur_p;
    let facing_bet = game.contributions[opp] > game.contributions[cur_p];
    nodes[idx] = FlopNode::Decision {
        player: cur_p,
        facing_bet,
        turn_idx,
        legal: legal_buf,
        legal_len,
        children,
        regrets: tables.regrets,
        strat_sums: tables.strat_sums,
        opp_locks: tables.opp_locks,
    };
    idx
}

#[inline]
fn turn_leaf_cell_payoff_p0(
    tm: &TurnBranchMatrix,
    cell_ho: (usize, usize),
    my_player: usize,
    contribs: (f64, f64),
    eff_rem: f64,
    is_river_leaf: bool,
) -> f64 {
    let (h, o) = cell_ho;
    let o_len = tm.opp_base.len();
    let (p0_c, p1_c) = contribs;
    let cell = h * o_len + o;
    let (win_eff_p0, lose_eff_p0) = if my_player == 0 {
        (tm.win_mat[cell], tm.lose_mat[cell])
    } else {
        (tm.lose_mat[cell], tm.win_mat[cell])
    };
    let compat = tm.compat_mat[cell];
    let ret0 = win_eff_p0 * p1_c - lose_eff_p0 * p0_c;
    if eff_rem <= 1.0 || compat <= 1e-12 {
        return ret0;
    }

    let (b0_base, b1_base) = if my_player == 0 {
        (tm.hero_base[h] as usize, tm.opp_base[o] as usize)
    } else {
        (tm.opp_base[o] as usize, tm.hero_base[h] as usize)
    };
    let (leaf_round, street_mult) = if is_river_leaf {
        (ROUND_RIVER, 1.0f64)
    } else {
        (ROUND_TURN, 1.25f64)
    };
    let (bet0, fold0) = leaf_policy_propensities(b0_base, b0_base, leaf_round, 0);
    let (bet1, fold1) = leaf_policy_propensities(b1_base, b1_base, leaf_round, 0);

    let pot = p0_c + p1_c;
    let base_bet_size = (pot * 0.55).min(eff_rem * 0.70);
    let showdown_sign = ((win_eff_p0 - lose_eff_p0) / compat).clamp(-1.0, 1.0);

    let eff_bet0 = bet0 * 1.08 * 0.48 * street_mult;
    let ip_delta = eff_bet0
        * (fold1 * (compat * (pot - p0_c) - ret0)
            + (1.0 - fold1) * showdown_sign * base_bet_size * compat);

    let eff_bet1 = bet1 * (1.0 - 0.5 * bet0) * 0.92 * 0.48 * street_mult;
    let oop_delta = eff_bet1
        * (fold0 * (compat * (-p0_c) - ret0)
            + (1.0 - fold0) * showdown_sign * base_bet_size * compat);

    let impl_scale = (pot * 0.35).min(eff_rem * 0.45);
    let implied = if (BUCKET_STRONG_DRAW_MIN..BUCKET_WEAK_PAIR_MIN).contains(&b0_base)
        && b1_base >= BUCKET_WEAK_PAIR_MIN
        && win_eff_p0 > lose_eff_p0
    {
        impl_scale * (1.0 - fold1) * compat
    } else if (BUCKET_STRONG_DRAW_MIN..BUCKET_WEAK_PAIR_MIN).contains(&b1_base)
        && b0_base >= BUCKET_WEAK_PAIR_MIN
        && lose_eff_p0 > win_eff_p0
    {
        -(impl_scale * (1.0 - fold0) * compat)
    } else {
        0.0
    };

    ret0 + ip_delta + oop_delta + implied
}

fn build_turn_leaf_payoff_mat(
    ranges: &FlopRanges,
    turn_idx: Option<usize>,
    contribs: (f64, f64),
    my_player: usize,
    stack_size: i32,
) -> Vec<f64> {
    let h_len = ranges.hero_buckets.len();
    let o_len = ranges.opp_buckets.len();
    let mat_len = h_len * o_len;
    let max_c = contribs.0.max(contribs.1);
    let eff_rem = (stack_size as f64 - max_c).max(0.0);
    let is_river_leaf = turn_idx.is_some();
    let mut payoff_p0_mat = vec![0.0f64; mat_len];
    let t_range = match turn_idx {
        Some(ti) => ti..ti + 1,
        None => 0..ranges.turns.len(),
    };
    for ti in t_range {
        let tm = &ranges.turns[ti];
        let w_t = if is_river_leaf { 1.0 } else { tm.prob };
        for h in 0..h_len {
            let row = h * o_len;
            for o in 0..o_len {
                payoff_p0_mat[row + o] += w_t
                    * turn_leaf_cell_payoff_p0(
                        tm,
                        (h, o),
                        my_player,
                        contribs,
                        eff_rem,
                        is_river_leaf,
                    );
            }
        }
    }
    payoff_p0_mat
}

fn fill_flop_showdown_ev(
    ws: &mut SolverWorkspace,
    depth: usize,
    win_mat: &[f64],
    lose_mat: &[f64],
    counts: (usize, usize),
    contribs: (f64, f64),
    cfg: FlopSweepCfg,
) {
    let (h_len, o_len) = counts;
    let (p0_c, p1_c) = contribs;
    let (win_pay, lose_pay) = if cfg.player == 0 {
        (p1_c, -p0_c)
    } else {
        (p0_c, -p1_c)
    };
    let (cur_slice, _) = ws.frames.split_at_mut(depth + 1);
    let frame = &mut cur_slice[depth];
    if cfg.is_hero_sweep {
        let opp_r = &frame.cur_opp_reach;
        for (h, slot) in frame.ret_ev.iter_mut().enumerate().take(h_len) {
            let row = h * o_len;
            let wrow = &win_mat[row..row + o_len];
            let lrow = &lose_mat[row..row + o_len];
            let mut acc = 0.0f64;
            for o in 0..o_len {
                acc += opp_r[o] * (wrow[o] * win_pay + lrow[o] * lose_pay);
            }
            *slot = acc;
        }
    } else {
        let hero_r = &frame.cur_hero_reach;
        for (o, slot) in frame.ret_ev.iter_mut().enumerate().take(o_len) {
            let mut acc = 0.0f64;
            for (h, &hw) in hero_r.iter().enumerate().take(h_len) {
                let cell = h * o_len + o;
                acc += hw * (lose_mat[cell] * win_pay + win_mat[cell] * lose_pay);
            }
            *slot = acc;
        }
    }
}

#[inline]
fn fill_turn_leaf_ev(
    frame: &mut DepthFrame,
    payoff_p0_mat: &[f64],
    h_len: usize,
    o_len: usize,
    cfg: FlopSweepCfg,
) {
    let sign = if cfg.player == 0 { 1.0 } else { -1.0 };
    if cfg.is_hero_sweep {
        let opp_r = &frame.cur_opp_reach;
        for (h, slot) in frame.ret_ev.iter_mut().enumerate().take(h_len) {
            let row = &payoff_p0_mat[h * o_len..(h + 1) * o_len];
            let mut acc = 0.0f64;
            for o in 0..o_len {
                acc += opp_r[o] * row[o];
            }
            *slot = sign * acc;
        }
    } else {
        let hero_r = &frame.cur_hero_reach;
        for (o, slot) in frame.ret_ev.iter_mut().enumerate().take(o_len) {
            let mut acc = 0.0f64;
            for (h, &hw) in hero_r.iter().enumerate().take(h_len) {
                acc += hw * payoff_p0_mat[h * o_len + o];
            }
            *slot = sign * acc;
        }
    }
}

fn traverse_flop_cfr(
    nodes: &mut [FlopNode],
    ranges: &FlopRanges,
    ws: &mut SolverWorkspace,
    depth: usize,
    node_idx: usize,
    my_player: usize,
    cfg: FlopSweepCfg,
) {
    ws.ensure_depth(depth + 1);
    let h_len = ranges.hero_buckets.len();
    let o_len = ranges.opp_buckets.len();
    let active_len = if cfg.is_hero_sweep { h_len } else { o_len };

    match &nodes[node_idx] {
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
            fill_flop_showdown_ev(
                ws,
                depth,
                win_mat,
                lose_mat,
                (h_len, o_len),
                (*p0_contrib, *p1_contrib),
                cfg,
            );
        }
        FlopNode::TurnLeaf { payoff_p0_mat } => {
            fill_turn_leaf_ev(&mut ws.frames[depth], payoff_p0_mat, h_len, o_len, cfg);
        }
        FlopNode::ChanceTurn { branches } => {
            let mut branches_buf = [(0usize, 0.0f64); MAX_STRATIFIED_TURNS_D2];
            let n_br = branches.len().min(MAX_STRATIFIED_TURNS_D2);
            branches_buf[..n_br].copy_from_slice(&branches[..n_br]);
            ws.frames[depth].ret_ev[..active_len].fill(0.0);
            for &(child_idx, prob) in &branches_buf[..n_br] {
                {
                    let (cur_slice, next_slice) = ws.frames.split_at_mut(depth + 1);
                    next_slice[0]
                        .cur_hero_reach
                        .copy_from_slice(&cur_slice[depth].cur_hero_reach);
                    next_slice[0]
                        .cur_opp_reach
                        .copy_from_slice(&cur_slice[depth].cur_opp_reach);
                }
                traverse_flop_cfr(nodes, ranges, ws, depth + 1, child_idx, my_player, cfg);
                let (cur_slice, next_slice) = ws.frames.split_at_mut(depth + 1);
                let cur = &mut cur_slice[depth];
                let next = &next_slice[0];
                for i in 0..active_len {
                    cur.ret_ev[i] += prob * next.ret_ev[i];
                }
            }
        }
        FlopNode::Decision { .. } => {
            traverse_flop_decision(nodes, ranges, ws, depth, node_idx, my_player, cfg);
        }
    }
}

fn traverse_flop_decision(
    nodes: &mut [FlopNode],
    ranges: &FlopRanges,
    ws: &mut SolverWorkspace,
    depth: usize,
    node_idx: usize,
    my_player: usize,
    cfg: FlopSweepCfg,
) {
    let h_len = ranges.hero_buckets.len();
    let o_len = ranges.opp_buckets.len();
    let (dec_player, legal, legal_len, children) = match &nodes[node_idx] {
        FlopNode::Decision {
            player,
            facing_bet,
            turn_idx,
            legal,
            legal_len,
            children,
            regrets,
            opp_locks,
            ..
        } => {
            let act_slice = &legal[..*legal_len];
            let strats = &mut ws.frames[depth].node_strats;
            let count = if (*player == cfg.player) == cfg.is_hero_sweep {
                h_len
            } else {
                o_len
            };
            let is_opp_node = (*player != cfg.player) == cfg.is_hero_sweep;
            for i in 0..count {
                let mut st = regret_match_legal(&regrets[i], act_slice);
                if cfg.is_hero_sweep && is_opp_node && cfg.has_opp_lock {
                    let base_b = match turn_idx {
                        Some(ti) => ranges.turns[*ti].opp_base[i] as usize,
                        None => ranges.opp_bases[i] as usize,
                    };
                    let (fold_m, raise_m) = opp_locks[i];
                    apply_opponent_node_lock_weights(
                        &mut st,
                        *facing_bet,
                        Some(base_b),
                        fold_m,
                        raise_m,
                        act_slice,
                    );
                }
                strats[i] = st;
            }
            (*player, *legal, *legal_len, *children)
        }
        _ => return,
    };

    let active_len = if cfg.is_hero_sweep { h_len } else { o_len };
    if dec_player == cfg.player {
        for (k, &a) in legal.iter().enumerate().take(legal_len) {
            let act = a as usize;
            {
                let (cur_slice, next_slice) = ws.frames.split_at_mut(depth + 1);
                let cur = &cur_slice[depth];
                let next = &mut next_slice[0];
                if cfg.is_hero_sweep {
                    for h in 0..h_len {
                        next.cur_hero_reach[h] = cur.cur_hero_reach[h] * cur.node_strats[h][act];
                    }
                    next.cur_opp_reach.copy_from_slice(&cur.cur_opp_reach);
                } else {
                    for o in 0..o_len {
                        next.cur_opp_reach[o] = cur.cur_opp_reach[o] * cur.node_strats[o][act];
                    }
                    next.cur_hero_reach.copy_from_slice(&cur.cur_hero_reach);
                }
            }
            traverse_flop_cfr(nodes, ranges, ws, depth + 1, children[act], my_player, cfg);
            let (cur_slice, next_slice) = ws.frames.split_at_mut(depth + 1);
            cur_slice[depth].child_evs[k][..active_len]
                .copy_from_slice(&next_slice[0].ret_ev[..active_len]);
        }

        if let FlopNode::Decision {
            regrets,
            strat_sums,
            ..
        } = &mut nodes[node_idx]
        {
            cfr_plus_decision_update(
                &mut ws.frames[depth],
                regrets,
                strat_sums,
                cfg.is_hero_sweep,
                active_len,
                &legal[..legal_len],
                cfg.strat_w,
            );
        }
    } else {
        ws.frames[depth].ret_ev[..active_len].fill(0.0);
        for &a in &legal[..legal_len] {
            let act = a as usize;
            let mut branch_mass = 0.0f64;
            {
                let (cur_slice, next_slice) = ws.frames.split_at_mut(depth + 1);
                let cur = &cur_slice[depth];
                let next = &mut next_slice[0];
                if cfg.is_hero_sweep {
                    for o in 0..o_len {
                        let w = cur.cur_opp_reach[o] * cur.node_strats[o][act];
                        next.cur_opp_reach[o] = w;
                        branch_mass += w;
                    }
                    if branch_mass > 1e-15 {
                        next.cur_hero_reach.copy_from_slice(&cur.cur_hero_reach);
                    }
                } else {
                    for h in 0..h_len {
                        let w = cur.cur_hero_reach[h] * cur.node_strats[h][act];
                        next.cur_hero_reach[h] = w;
                        branch_mass += w;
                    }
                    if branch_mass > 1e-15 {
                        next.cur_opp_reach.copy_from_slice(&cur.cur_opp_reach);
                    }
                }
            }
            if branch_mass > 1e-15 {
                traverse_flop_cfr(nodes, ranges, ws, depth + 1, children[act], my_player, cfg);
                let (cur_slice, next_slice) = ws.frames.split_at_mut(depth + 1);
                let cur = &mut cur_slice[depth];
                let next = &next_slice[0];
                for i in 0..active_len {
                    cur.ret_ev[i] += next.ret_ev[i];
                }
            }
        }
    }
}

fn eval_flop_exact_avg(
    nodes: &[FlopNode],
    ranges: &FlopRanges,
    node_idx: usize,
    opp_reach: &[f64],
    my_player: usize,
    has_opp_lock: bool,
) -> f64 {
    let o_len = ranges.opp_buckets.len();
    match &nodes[node_idx] {
        FlopNode::Fold { turn_idx, payoffs } => {
            let compat = match turn_idx {
                Some(ti) => &ranges.turns[*ti].compat_mat,
                None => &ranges.allin_compat_mat,
            };
            let mut compat_mass = 0.0f64;
            for (o, &w) in opp_reach.iter().enumerate().take(o_len) {
                compat_mass += w * compat[o];
            }
            compat_mass * payoffs[my_player]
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
            let (win_pay, lose_pay) = if my_player == 0 {
                (*p1_contrib, -*p0_contrib)
            } else {
                (*p0_contrib, -*p1_contrib)
            };
            let mut ev = 0.0f64;
            for (o, &w) in opp_reach.iter().enumerate().take(o_len) {
                ev += w * (win_mat[o] * win_pay + lose_mat[o] * lose_pay);
            }
            ev
        }
        FlopNode::TurnLeaf { payoff_p0_mat } => {
            let sign = if my_player == 0 { 1.0 } else { -1.0 };
            let mut ev = 0.0f64;
            for (o, &ow) in opp_reach.iter().enumerate().take(o_len) {
                ev += ow * payoff_p0_mat[o];
            }
            sign * ev
        }
        FlopNode::ChanceTurn { branches } => {
            let mut ev = 0.0f64;
            for &(child_idx, prob) in branches {
                ev += prob
                    * eval_flop_exact_avg(
                        nodes,
                        ranges,
                        child_idx,
                        opp_reach,
                        my_player,
                        has_opp_lock,
                    );
            }
            ev
        }
        FlopNode::Decision {
            player,
            facing_bet,
            turn_idx,
            legal,
            legal_len,
            children,
            regrets,
            strat_sums,
            opp_locks,
        } => {
            let act_slice = &legal[..*legal_len];
            if *player == my_player {
                let st = normalize_avg_legal(&strat_sums[0], &regrets[0], act_slice);
                let mut ev = 0.0f64;
                for &a in act_slice {
                    let ai = a as usize;
                    if st[ai] > 1e-12 {
                        ev += st[ai]
                            * eval_flop_exact_avg(
                                nodes,
                                ranges,
                                children[ai],
                                opp_reach,
                                my_player,
                                has_opp_lock,
                            );
                    }
                }
                ev
            } else {
                let mut next_opp = vec![0.0f64; o_len];
                let mut opp_strats = vec![[0.0f64; HOLDEM_NUM_ACTIONS]; o_len];
                for o in 0..o_len {
                    let mut st = normalize_avg_legal(&strat_sums[o], &regrets[o], act_slice);
                    if has_opp_lock {
                        let base_b = match turn_idx {
                            Some(ti) => ranges.turns[*ti].opp_base[o] as usize,
                            None => ranges.opp_bases[o] as usize,
                        };
                        let (fold_m, raise_m) = opp_locks[o];
                        apply_opponent_node_lock_weights(
                            &mut st,
                            *facing_bet,
                            Some(base_b),
                            fold_m,
                            raise_m,
                            act_slice,
                        );
                    }
                    opp_strats[o] = st;
                }
                let mut total_ev = 0.0f64;
                for &a in act_slice {
                    let ai = a as usize;
                    let mut sum_w = 0.0f64;
                    for o in 0..o_len {
                        let w = opp_reach[o] * opp_strats[o][ai];
                        next_opp[o] = w;
                        sum_w += w;
                    }
                    if sum_w > 1e-15 {
                        total_ev += eval_flop_exact_avg(
                            nodes,
                            ranges,
                            children[ai],
                            &next_opp,
                            my_player,
                            has_opp_lock,
                        );
                    }
                }
                total_ev
            }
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
    let is_wet_flop = board_3[0].suit == board_3[1].suit
        || board_3[1].suit == board_3[2].suit
        || board_3[0].suit == board_3[2].suit;
    let placeholder_t = ranges.turns[0].card;
    let root_game = TexasHoldemGame {
        hole: [*iter_ctx.hole, *iter_ctx.hole],
        board: Board::from_slice(&board_3),
        deck_remaining: DeckRemaining::from_slice(&[placeholder_t, placeholder_t]),
        history: *iter_ctx.hist_rounds,
        contributions: iter_ctx.contributions,
        current_player: iter_ctx.my_player,
        round: ROUND_FLOP,
        raises_this_round: iter_ctx.raises_this_round,
        stack_size: iter_ctx.stack_size,
        terminal: false,
        returns: [0.0, 0.0],
        showdown_outcome: i8::MIN,
        is_wet_flop,
    };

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
    build_flop_node(&mut nodes, &root_game, None, None, &cfg);
    if nodes.is_empty() {
        return None;
    }

    let (root_legal, root_legal_len, root_children) = match &nodes[0] {
        FlopNode::Decision {
            legal,
            legal_len,
            children,
            ..
        } => (*legal, *legal_len, *children),
        _ => {
            let mut root_strategy = [0.0f64; HOLDEM_NUM_ACTIONS];
            root_strategy[CALL_CHECK as usize] = 1.0;
            let mut root_legal = [0u8; HOLDEM_NUM_ACTIONS];
            root_legal[0] = CALL_CHECK;
            return Some(ExactSolveResult {
                root_strategy,
                root_legal,
                root_legal_len: 1,
                root_action_evs: [0.0; HOLDEM_NUM_ACTIONS],
            });
        }
    };

    let has_opp_lock = opp_prior_bias.is_some() || opp_profile.is_some();
    let opp_player = 1 - iter_ctx.my_player;
    let flop_iters = (effective_iterations / 16).clamp(48, 140);
    let burn_in = flop_iters / 4;
    let mut ws = SolverWorkspace::new(ranges.hero_buckets.len(), ranges.opp_buckets.len());

    for t in 0..flop_iters {
        let strat_w = if t >= burn_in {
            (t - burn_in + 1) as f64
        } else {
            0.0
        };
        ws.frames[0]
            .cur_hero_reach
            .copy_from_slice(&ranges.hero_reach_init);
        ws.frames[0]
            .cur_opp_reach
            .copy_from_slice(&ranges.opp_reach_init);
        traverse_flop_cfr(
            &mut nodes,
            &ranges,
            &mut ws,
            0,
            0,
            iter_ctx.my_player,
            FlopSweepCfg {
                player: iter_ctx.my_player,
                is_hero_sweep: true,
                has_opp_lock,
                strat_w,
            },
        );

        ws.frames[0]
            .cur_hero_reach
            .copy_from_slice(&ranges.hero_reach_init);
        ws.frames[0]
            .cur_opp_reach
            .copy_from_slice(&ranges.opp_reach_init);
        traverse_flop_cfr(
            &mut nodes,
            &ranges,
            &mut ws,
            0,
            0,
            iter_ctx.my_player,
            FlopSweepCfg {
                player: opp_player,
                is_hero_sweep: false,
                has_opp_lock: false,
                strat_w,
            },
        );
    }

    let root_strategy = match &nodes[0] {
        FlopNode::Decision {
            regrets,
            strat_sums,
            legal,
            legal_len,
            ..
        } => normalize_avg_legal(&strat_sums[0], &regrets[0], &legal[..*legal_len]),
        _ => [0.0; HOLDEM_NUM_ACTIONS],
    };

    let mut root_action_evs = [0.0f64; HOLDEM_NUM_ACTIONS];
    if compute_root_evs {
        for &a in &root_legal[..root_legal_len] {
            let ai = a as usize;
            root_action_evs[ai] = eval_flop_exact_avg(
                &nodes,
                &ranges,
                root_children[ai],
                &ranges.opp_reach_init,
                iter_ctx.my_player,
                has_opp_lock,
            );
        }
    }

    Some(ExactSolveResult {
        root_strategy,
        root_legal,
        root_legal_len,
        root_action_evs,
    })
}
