/*!
 * Exact Deterministic Vectorized 2-Street Turn+River CFR+ Solver.
 *
 * Compresses Turn ranges into `(base_bucket, score)` quantile buckets (`<= 12`, with
 * Hero's exact hand preserved in slot 0), evaluates exact 44-card All-In River showdown
 * expectations plus `<= 8` stratified River board runouts with blocker-aware compatibility matrices.
 */

use super::exact_common::{
    DecisionNodeInitCfg, ExactSolveResult, ScoredCardCombo, SolverWorkspace, card_id,
    cfr_plus_decision_update, fill_fold_ev_compat, init_decision_node_tables, normalize_avg_legal,
    pairwise_sorted_win_lose_compat, push_unique_action, regret_match_legal, same_hole_cards,
    select_stratified_cards,
};
use super::reach::OpponentReachDistribution;
use super::solver::{OppStreetProfile, SubgameIterContext};
use super::traversal::{apply_opponent_node_lock_weights, filter_subgame_legal_actions_buf};
use crate::{
    cfr::abstraction::{postflop_equity_bucket, postflop_equity_bucket_with_score},
    game::{
        config::{
            CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, NUM_COMMUNITY_CARDS, NUM_SUITS, RAISE_HALF_POT,
            RAISE_MIN, RAISE_THIRD_POT, ROUND_RIVER, ROUND_TURN,
        },
        holdem::{ALL_52_CARDS, Board, Card, DeckRemaining, TexasHoldemGame, evaluate_7cards},
    },
};

const MAX_TURN_BUCKETS: usize = 12;
const MAX_STRATIFIED_RIVERS: usize = 8;
const TURN_BOARD_CARDS: usize = 4;

struct TurnBucket {
    base_bucket: u8,
    combos: Vec<([Card; 2], f64)>,
}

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
    hero_buckets: Vec<TurnBucket>,
    opp_buckets: Vec<TurnBucket>,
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
        branches: Vec<(usize, f64)>,
    },
    Decision {
        player: usize,
        facing_bet: bool,
        river_idx: Option<usize>,
        legal: [u8; HOLDEM_NUM_ACTIONS],
        legal_len: usize,
        children: [usize; HOLDEM_NUM_ACTIONS],
        regrets: Vec<[f64; HOLDEM_NUM_ACTIONS]>,
        strat_sums: Vec<[f64; HOLDEM_NUM_ACTIONS]>,
        opp_locks: Vec<(f64, f64)>,
    },
}

#[derive(Clone, Copy)]
struct TurnSweepCfg {
    player: usize,
    is_hero_sweep: bool,
    has_opp_lock: bool,
    strat_w: f64,
}

fn finalize_turn_bucket(group: &[(u8, u64, [Card; 2], f64)]) -> (TurnBucket, f64) {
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
        TurnBucket {
            base_bucket: best_base,
            combos,
        },
        total_w,
    )
}

fn cluster_turn_quantiles(
    mut entries: Vec<(u8, u64, [Card; 2], f64)>,
) -> (Vec<TurnBucket>, Vec<f64>) {
    if entries.is_empty() {
        return (Vec::new(), Vec::new());
    }
    entries.sort_unstable_by_key(|&(base, score, _, _)| (base, score));

    let total_w: f64 = entries.iter().map(|e| e.3).sum();
    let target_w = (total_w / MAX_TURN_BUCKETS as f64).max(1e-15);
    let mut buckets = Vec::with_capacity(MAX_TURN_BUCKETS);
    let mut weights = Vec::with_capacity(MAX_TURN_BUCKETS);

    let mut start = 0usize;
    let mut cur_w = 0.0f64;
    for idx in 0..entries.len() {
        cur_w += entries[idx].3;
        let is_last = idx + 1 == entries.len();
        let next_same_group = !is_last
            && (entries[idx + 1].0, entries[idx + 1].1) == (entries[idx].0, entries[idx].1);
        let can_split = buckets.len() + 1 < MAX_TURN_BUCKETS;
        if is_last || (!next_same_group && cur_w >= target_w && can_split) {
            let (b, bw) = finalize_turn_bucket(&entries[start..=idx]);
            buckets.push(b);
            weights.push(bw);
            start = idx + 1;
            cur_w = 0.0;
        }
    }
    (buckets, weights)
}

fn eval_bucket_for_river(
    bucket: &TurnBucket,
    board_5: &[Card; NUM_COMMUNITY_CARDS],
    river_card: Card,
    need_base: bool,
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
        if need_base && w > best_w {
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

    Some(if need_base {
        postflop_equity_bucket_with_score(&best_combo, board_5, best_score) as u8
    } else {
        bucket.base_bucket
    })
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

    let mut opp_entries = Vec::with_capacity(opp_dist.combos.len());
    for (&combo, &w) in opp_dist.combos.iter().zip(opp_dist.weights.iter()) {
        if !w.is_finite() || w <= 1e-12 {
            continue;
        }
        let base = postflop_equity_bucket(&combo, &board_4) as u8;
        let score = evaluate_7cards(&combo, &board_4);
        opp_entries.push((base, score, combo, w));
    }
    let (opp_buckets, mut opp_reach_init) = cluster_turn_quantiles(opp_entries);
    let opp_total: f64 = opp_reach_init.iter().sum();
    if opp_buckets.is_empty() || opp_total <= 1e-12 {
        return None;
    }
    let inv_opp = 1.0 / opp_total;
    for w in &mut opp_reach_init {
        *w *= inv_opp;
    }

    let hero_turn_base = postflop_equity_bucket(&hole, &board_4) as u8;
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
        let base = postflop_equity_bucket(&combo, &board_4) as u8;
        let score = evaluate_7cards(&combo, &board_4);
        hero_entries.push((base, score, combo, w));
    }
    let (mut other_hero_buckets, other_hero_weights) = cluster_turn_quantiles(hero_entries);
    let mut hero_buckets = Vec::with_capacity(other_hero_buckets.len() + 1);
    let mut hero_reach_init = Vec::with_capacity(other_hero_weights.len() + 1);

    hero_buckets.push(TurnBucket {
        base_bucket: hero_turn_base,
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

    let all_rivers: Vec<Card> = ALL_52_CARDS
        .iter()
        .copied()
        .filter(|c| !hole.contains(c) && !board_4.contains(c))
        .collect();
    let selected = select_stratified_cards(&all_rivers, &board_4, MAX_STRATIFIED_RIVERS);
    if selected.is_empty() {
        return None;
    }

    let h_len = hero_buckets.len();
    let o_len = opp_buckets.len();
    let mat_len = h_len * o_len;
    let mut allin_win_sum = vec![0.0f64; mat_len];
    let mut allin_lose_sum = vec![0.0f64; mat_len];
    let mut allin_compat_sum = vec![0.0f64; mat_len];
    let mut allin_cnt_sum = vec![0.0f64; mat_len];

    let mut rivers = Vec::with_capacity(selected.len());
    let mut selected_map = [None; 52];
    for (idx, &(card, prob)) in selected.iter().enumerate() {
        selected_map[(card.rank as usize) * NUM_SUITS + (card.suit as usize)] = Some((idx, prob));
        rivers.push(RiverMatrix {
            card,
            prob,
            win_mat: Vec::new(),
            lose_mat: Vec::new(),
            compat_mat: Vec::new(),
            hero_base: vec![0; h_len],
            opp_base: vec![0; o_len],
        });
    }

    let mut hero_eval: Vec<Vec<ScoredCardCombo>> = vec![Vec::new(); h_len];
    let mut opp_eval: Vec<Vec<ScoredCardCombo>> = vec![Vec::new(); o_len];
    let mut opp_valid = vec![false; o_len];
    let mut hero_valid = vec![false; h_len];

    for &river_card in &all_rivers {
        let board_5 = [board_4[0], board_4[1], board_4[2], board_4[3], river_card];
        let sel_idx =
            selected_map[(river_card.rank as usize) * NUM_SUITS + (river_card.suit as usize)];
        let need_base = sel_idx.is_some();

        let mut h_bases = [0u8; MAX_TURN_BUCKETS + 1];
        let mut o_bases = [0u8; MAX_TURN_BUCKETS + 1];
        for (h, hb) in hero_buckets.iter().enumerate() {
            if let Some(b) =
                eval_bucket_for_river(hb, &board_5, river_card, need_base, &mut hero_eval[h])
            {
                hero_valid[h] = true;
                h_bases[h] = b;
            } else {
                hero_valid[h] = false;
            }
        }
        for (o, ob) in opp_buckets.iter().enumerate() {
            if let Some(b) =
                eval_bucket_for_river(ob, &board_5, river_card, need_base, &mut opp_eval[o])
            {
                opp_valid[o] = true;
                o_bases[o] = b;
            } else {
                opp_valid[o] = false;
            }
        }

        let mut s_win = if sel_idx.is_some() {
            vec![0.5f64; mat_len]
        } else {
            Vec::new()
        };
        let mut s_lose = if sel_idx.is_some() {
            vec![0.5f64; mat_len]
        } else {
            Vec::new()
        };
        let mut s_compat = if sel_idx.is_some() {
            vec![1.0f64; mat_len]
        } else {
            Vec::new()
        };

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
                allin_win_sum[cell] += win_c;
                allin_lose_sum[cell] += lose_c;
                allin_compat_sum[cell] += compat_c;
                allin_cnt_sum[cell] += 1.0;
                if sel_idx.is_some() {
                    s_win[cell] = win_c;
                    s_lose[cell] = lose_c;
                    s_compat[cell] = compat_c;
                }
            }
        }

        if let Some((r_idx, _)) = sel_idx {
            let rm = &mut rivers[r_idx];
            rm.win_mat = s_win;
            rm.lose_mat = s_lose;
            rm.compat_mat = s_compat;
            rm.hero_base.copy_from_slice(&h_bases[..h_len]);
            rm.opp_base.copy_from_slice(&o_bases[..o_len]);
        }
    }

    let mut allin_win_mat = vec![0.5f64; mat_len];
    let mut allin_lose_mat = vec![0.5f64; mat_len];
    let mut allin_compat_mat = vec![1.0f64; mat_len];
    for c in 0..mat_len {
        let cnt = allin_cnt_sum[c];
        if cnt > 0.0 {
            let inv = 1.0 / cnt;
            allin_win_mat[c] = allin_win_sum[c] * inv;
            allin_lose_mat[c] = allin_lose_sum[c] * inv;
            allin_compat_mat[c] = allin_compat_sum[c] * inv;
        }
    }

    Some(TurnRanges {
        hero_buckets,
        opp_buckets,
        hero_bases,
        opp_bases,
        hero_reach_init,
        opp_reach_init,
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

#[inline]
fn filter_turn_tree_actions_buf(
    game: &TexasHoldemGame,
    cur_p: usize,
    is_root: bool,
    in_river: bool,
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

    if in_river {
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

fn build_turn_node(
    nodes: &mut Vec<TurnNode>,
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
            branches: Vec::new(),
        });
        let mut branches = Vec::with_capacity(cfg.ranges.rivers.len());
        let prefix = [game.board[0], game.board[1], game.board[2], game.board[3]];
        for (r_idx, sr) in cfg.ranges.rivers.iter().enumerate() {
            let mut river_game = *game;
            river_game.board =
                Board::from_slice(&[prefix[0], prefix[1], prefix[2], prefix[3], sr.card]);
            river_game.deck_remaining = DeckRemaining::from_slice(&[]);
            let child = build_turn_node(nodes, &river_game, None, Some(r_idx), cfg);
            branches.push((child, sr.prob));
        }
        nodes[idx] = TurnNode::ChanceRiver { branches };
        return idx;
    }

    let is_root = idx == 0;
    let cur_p = game.current_player();
    let mut legal_buf = [0u8; HOLDEM_NUM_ACTIONS];
    let legal_len =
        filter_turn_tree_actions_buf(game, cur_p, is_root, river_idx.is_some(), &mut legal_buf);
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

    nodes.push(TurnNode::Fold {
        river_idx,
        payoffs: [0.0, 0.0],
    });
    let mut children = [0usize; HOLDEM_NUM_ACTIONS];
    for &a in legal {
        let next_game = game.apply_action(a);
        children[a as usize] = build_turn_node(nodes, &next_game, Some(a), river_idx, cfg);
    }

    let opp = 1 - cur_p;
    let facing_bet = game.contributions[opp] > game.contributions[cur_p];
    nodes[idx] = TurnNode::Decision {
        player: cur_p,
        facing_bet,
        river_idx,
        legal: legal_buf,
        legal_len,
        children,
        regrets: tables.regrets,
        strat_sums: tables.strat_sums,
        opp_locks: tables.opp_locks,
    };
    idx
}

fn fill_showdown_ev(
    ws: &mut SolverWorkspace,
    depth: usize,
    win_mat: &[f64],
    lose_mat: &[f64],
    counts: (usize, usize),
    contribs: (f64, f64),
    cfg: TurnSweepCfg,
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

fn traverse_turn_cfr(
    nodes: &mut [TurnNode],
    ranges: &TurnRanges,
    ws: &mut SolverWorkspace,
    depth: usize,
    node_idx: usize,
    cfg: TurnSweepCfg,
) {
    ws.ensure_depth(depth + 1);
    let h_len = ranges.hero_buckets.len();
    let o_len = ranges.opp_buckets.len();
    let active_len = if cfg.is_hero_sweep { h_len } else { o_len };

    match &nodes[node_idx] {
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
        }
        TurnNode::AllInShowdown {
            p0_contrib,
            p1_contrib,
        } => {
            fill_showdown_ev(
                ws,
                depth,
                &ranges.allin_win_mat,
                &ranges.allin_lose_mat,
                (h_len, o_len),
                (*p0_contrib, *p1_contrib),
                cfg,
            );
        }
        TurnNode::RiverShowdown {
            river_idx,
            p0_contrib,
            p1_contrib,
        } => {
            let rm = &ranges.rivers[*river_idx];
            fill_showdown_ev(
                ws,
                depth,
                &rm.win_mat,
                &rm.lose_mat,
                (h_len, o_len),
                (*p0_contrib, *p1_contrib),
                cfg,
            );
        }
        TurnNode::ChanceRiver { branches } => {
            let mut branches_buf = [(0usize, 0.0f64); MAX_STRATIFIED_RIVERS];
            let n_br = branches.len().min(MAX_STRATIFIED_RIVERS);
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
                traverse_turn_cfr(nodes, ranges, ws, depth + 1, child_idx, cfg);
                let (cur_slice, next_slice) = ws.frames.split_at_mut(depth + 1);
                let cur = &mut cur_slice[depth];
                let next = &next_slice[0];
                for i in 0..active_len {
                    cur.ret_ev[i] += prob * next.ret_ev[i];
                }
            }
        }
        TurnNode::Decision { .. } => {
            traverse_turn_decision(nodes, ranges, ws, depth, node_idx, cfg);
        }
    }
}

fn traverse_turn_decision(
    nodes: &mut [TurnNode],
    ranges: &TurnRanges,
    ws: &mut SolverWorkspace,
    depth: usize,
    node_idx: usize,
    cfg: TurnSweepCfg,
) {
    let h_len = ranges.hero_buckets.len();
    let o_len = ranges.opp_buckets.len();
    let (dec_player, legal, legal_len, children) = match &nodes[node_idx] {
        TurnNode::Decision {
            player,
            facing_bet,
            river_idx,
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
                    let base_b = match river_idx {
                        Some(r_idx) => ranges.rivers[*r_idx].opp_base[i] as usize,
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
            traverse_turn_cfr(nodes, ranges, ws, depth + 1, children[act], cfg);
            let (cur_slice, next_slice) = ws.frames.split_at_mut(depth + 1);
            cur_slice[depth].child_evs[k][..active_len]
                .copy_from_slice(&next_slice[0].ret_ev[..active_len]);
        }

        if let TurnNode::Decision {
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
                traverse_turn_cfr(nodes, ranges, ws, depth + 1, children[act], cfg);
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

fn eval_turn_exact_avg(
    nodes: &[TurnNode],
    ranges: &TurnRanges,
    node_idx: usize,
    opp_reach: &[f64],
    my_player: usize,
    has_opp_lock: bool,
) -> f64 {
    let o_len = ranges.opp_buckets.len();
    match &nodes[node_idx] {
        TurnNode::Fold { river_idx, payoffs } => {
            let compat = match river_idx {
                Some(r_idx) => &ranges.rivers[*r_idx].compat_mat,
                None => &ranges.allin_compat_mat,
            };
            let mut compat_mass = 0.0f64;
            for (o, &w) in opp_reach.iter().enumerate().take(o_len) {
                compat_mass += w * compat[o];
            }
            compat_mass * payoffs[my_player]
        }
        TurnNode::AllInShowdown {
            p0_contrib,
            p1_contrib,
        } => {
            let (win_pay, lose_pay) = if my_player == 0 {
                (*p1_contrib, -*p0_contrib)
            } else {
                (*p0_contrib, -*p1_contrib)
            };
            let mut ev = 0.0f64;
            for (o, &w) in opp_reach.iter().enumerate().take(o_len) {
                ev += w * (ranges.allin_win_mat[o] * win_pay + ranges.allin_lose_mat[o] * lose_pay);
            }
            ev
        }
        TurnNode::RiverShowdown {
            river_idx,
            p0_contrib,
            p1_contrib,
        } => {
            let rm = &ranges.rivers[*river_idx];
            let (win_pay, lose_pay) = if my_player == 0 {
                (*p1_contrib, -*p0_contrib)
            } else {
                (*p0_contrib, -*p1_contrib)
            };
            let mut ev = 0.0f64;
            for (o, &w) in opp_reach.iter().enumerate().take(o_len) {
                ev += w * (rm.win_mat[o] * win_pay + rm.lose_mat[o] * lose_pay);
            }
            ev
        }
        TurnNode::ChanceRiver { branches } => {
            let mut ev = 0.0f64;
            for &(child_idx, prob) in branches {
                ev += prob
                    * eval_turn_exact_avg(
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
        TurnNode::Decision {
            player,
            facing_bet,
            river_idx,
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
                            * eval_turn_exact_avg(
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
                        let base_b = match river_idx {
                            Some(r_idx) => ranges.rivers[*r_idx].opp_base[o] as usize,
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
                        total_ev += eval_turn_exact_avg(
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
    let is_wet_flop = board_4[0].suit == board_4[1].suit
        || board_4[1].suit == board_4[2].suit
        || board_4[0].suit == board_4[2].suit;
    let placeholder_river = ranges.rivers[0].card;
    let root_game = TexasHoldemGame {
        hole: [*iter_ctx.hole, *iter_ctx.hole],
        board: Board::from_slice(&board_4),
        deck_remaining: DeckRemaining::from_slice(&[placeholder_river]),
        history: *iter_ctx.hist_rounds,
        contributions: iter_ctx.contributions,
        current_player: iter_ctx.my_player,
        round: ROUND_TURN,
        raises_this_round: iter_ctx.raises_this_round,
        stack_size: iter_ctx.stack_size,
        terminal: false,
        returns: [0.0, 0.0],
        showdown_outcome: i8::MIN,
        is_wet_flop,
    };

    let cfg = TurnTreeCfg {
        my_player: iter_ctx.my_player,
        ranges: &ranges,
        opp_prior_bias,
        opp_profile,
        blueprint_root_opt,
        max_depth_streets,
    };
    let mut nodes = Vec::with_capacity(512);
    build_turn_node(&mut nodes, &root_game, None, None, &cfg);
    if nodes.is_empty() {
        return None;
    }

    let (root_legal, root_legal_len, root_children) = match &nodes[0] {
        TurnNode::Decision {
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
    let turn_iters = (effective_iterations / 16).clamp(32, 96);
    let burn_in = turn_iters / 4;
    let mut ws = SolverWorkspace::new(ranges.hero_buckets.len(), ranges.opp_buckets.len());

    for t in 0..turn_iters {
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
        traverse_turn_cfr(
            &mut nodes,
            &ranges,
            &mut ws,
            0,
            0,
            TurnSweepCfg {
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
        traverse_turn_cfr(
            &mut nodes,
            &ranges,
            &mut ws,
            0,
            0,
            TurnSweepCfg {
                player: opp_player,
                is_hero_sweep: false,
                has_opp_lock: false,
                strat_w,
            },
        );
    }

    let root_strategy = match &nodes[0] {
        TurnNode::Decision {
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
            root_action_evs[ai] = eval_turn_exact_avg(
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
