/*!
 * Exact Deterministic Vectorized River CFR+ Solver.
 *
 * Compresses opponent and non-clairvoyant hero ranges into compact score-quantile
 * buckets (`<= 16`, with Hero's exact hand preserved in slot 0) and solves the
 * public River betting tree across blocker-aware showdown matrices with zero sampling noise.
 */

use super::exact_common::{
    DecisionNodeInitCfg, ExactSolveResult, ScoredCardCombo, SolverWorkspace, card_id,
    cfr_plus_decision_update, fill_fold_ev_compat, filter_exact_tree_actions_buf,
    init_decision_node_tables, normalize_avg_legal, pairwise_sorted_win_lose_compat,
    regret_match_legal, same_hole_cards,
};
use super::reach::OpponentReachDistribution;
use super::solver::{OppStreetProfile, SubgameIterContext};
use super::traversal::apply_opponent_node_lock_weights;
use crate::{
    cfr::abstraction::postflop_equity_bucket_with_score,
    game::{
        config::{CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, NUM_COMMUNITY_CARDS, ROUND_RIVER},
        holdem::{Board, Card, DeckRemaining, TexasHoldemGame, evaluate_7cards},
    },
};

const MAX_RIVER_BUCKETS: usize = 16;

struct RiverBucket {
    base_bucket: u8,
    combos: Vec<ScoredCardCombo>,
}

struct RiverRanges {
    hero_buckets: Vec<RiverBucket>,
    opp_buckets: Vec<RiverBucket>,
    hero_bases: Vec<u8>,
    opp_bases: Vec<u8>,
    hero_reach_init: Vec<f64>,
    opp_reach_init: Vec<f64>,
    /* Row-major `[hero_bucket * num_opp_buckets + opp_bucket]`. */
    win_mat: Vec<f64>,
    lose_mat: Vec<f64>,
    compat_mat: Vec<f64>,
}

#[derive(Clone)]
enum RiverNode {
    Fold {
        payoffs: [f64; 2],
    },
    Showdown {
        p0_contrib: f64,
        p1_contrib: f64,
    },
    Decision {
        player: usize,
        facing_bet: bool,
        legal: [u8; HOLDEM_NUM_ACTIONS],
        legal_len: usize,
        children: [usize; HOLDEM_NUM_ACTIONS],
        regrets: Vec<[f64; HOLDEM_NUM_ACTIONS]>,
        strat_sums: Vec<[f64; HOLDEM_NUM_ACTIONS]>,
        opp_locks: Vec<(f64, f64)>,
    },
}

fn finalize_quantile_bucket(
    group: &[(u64, [Card; 2], f64)],
    board_5: &[Card; NUM_COMMUNITY_CARDS],
) -> (RiverBucket, f64) {
    let mut combos: Vec<ScoredCardCombo> = Vec::with_capacity(group.len());
    let mut best_score = group[0].0;
    let mut best_combo = group[0].1;
    let mut best_w = -1.0f64;
    let mut total_w = 0.0f64;

    for &(score, combo, w) in group {
        combos.push((score, card_id(combo[0]), card_id(combo[1]), w));
        total_w += w;
        if w > best_w {
            best_w = w;
            best_combo = combo;
            best_score = score;
        }
    }

    let base_bucket = postflop_equity_bucket_with_score(&best_combo, board_5, best_score) as u8;
    let inv = if total_w > 1e-15 { 1.0 / total_w } else { 0.0 };
    for c in &mut combos {
        c.3 *= inv;
    }

    (
        RiverBucket {
            base_bucket,
            combos,
        },
        total_w,
    )
}

fn cluster_by_score_quantiles(
    mut entries: Vec<(u64, [Card; 2], f64)>,
    board_5: &[Card; NUM_COMMUNITY_CARDS],
) -> (Vec<RiverBucket>, Vec<f64>) {
    if entries.is_empty() {
        return (Vec::new(), Vec::new());
    }
    entries.sort_unstable_by_key(|&(score, _, _)| score);

    let total_w: f64 = entries.iter().map(|e| e.2).sum();
    let target_w = (total_w / MAX_RIVER_BUCKETS as f64).max(1e-15);
    let mut buckets = Vec::with_capacity(MAX_RIVER_BUCKETS);
    let mut bucket_weights = Vec::with_capacity(MAX_RIVER_BUCKETS);

    let mut start = 0usize;
    let mut cur_w = 0.0f64;
    for idx in 0..entries.len() {
        cur_w += entries[idx].2;
        let is_last = idx + 1 == entries.len();
        let next_same_score = !is_last && entries[idx + 1].0 == entries[idx].0;
        let can_split = buckets.len() + 1 < MAX_RIVER_BUCKETS;
        if is_last || (!next_same_score && cur_w >= target_w && can_split) {
            let (b, bw) = finalize_quantile_bucket(&entries[start..=idx], board_5);
            buckets.push(b);
            bucket_weights.push(bw);
            start = idx + 1;
            cur_w = 0.0;
        }
    }

    (buckets, bucket_weights)
}

fn build_river_ranges(
    hole: [Card; 2],
    board: &[Card],
    opp_dist: &OpponentReachDistribution,
    hero_dist: &OpponentReachDistribution,
) -> Option<RiverRanges> {
    if board.len() != NUM_COMMUNITY_CARDS {
        return None;
    }
    let board_5: [Card; NUM_COMMUNITY_CARDS] = [board[0], board[1], board[2], board[3], board[4]];

    let mut opp_entries = Vec::with_capacity(opp_dist.combos.len());
    for (&combo, &w) in opp_dist.combos.iter().zip(opp_dist.weights.iter()) {
        if !w.is_finite() || w <= 1e-12 {
            continue;
        }
        let score = evaluate_7cards(&combo, &board_5);
        opp_entries.push((score, combo, w));
    }
    let (opp_buckets, mut opp_reach_init) = cluster_by_score_quantiles(opp_entries, &board_5);
    let opp_total: f64 = opp_reach_init.iter().sum();
    if opp_buckets.is_empty() || opp_total <= 1e-12 {
        return None;
    }
    let inv_opp = 1.0 / opp_total;
    for w in &mut opp_reach_init {
        *w *= inv_opp;
    }

    let hero_score = evaluate_7cards(&hole, &board_5);
    let hero_base = postflop_equity_bucket_with_score(&hole, &board_5, hero_score) as u8;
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
        let score = evaluate_7cards(&combo, &board_5);
        hero_entries.push((score, combo, w));
    }

    let (mut other_hero_buckets, other_hero_weights) =
        cluster_by_score_quantiles(hero_entries, &board_5);
    let mut hero_buckets = Vec::with_capacity(other_hero_buckets.len() + 1);
    let mut hero_reach_init = Vec::with_capacity(other_hero_weights.len() + 1);

    let slot0_w = exact_hole_w.max(1e-4);
    hero_buckets.push(RiverBucket {
        base_bucket: hero_base,
        combos: vec![(hero_score, card_id(hole[0]), card_id(hole[1]), 1.0)],
    });
    hero_reach_init.push(slot0_w);
    hero_buckets.append(&mut other_hero_buckets);
    hero_reach_init.extend(other_hero_weights);

    let hero_total: f64 = hero_reach_init.iter().sum();
    let inv_hero = 1.0 / hero_total.max(1e-12);
    for w in &mut hero_reach_init {
        *w *= inv_hero;
    }

    let hero_bases: Vec<u8> = hero_buckets.iter().map(|b| b.base_bucket).collect();
    let opp_bases: Vec<u8> = opp_buckets.iter().map(|b| b.base_bucket).collect();
    let h_len = hero_buckets.len();
    let o_len = opp_buckets.len();
    let mat_len = h_len * o_len;
    let mut win_mat = vec![0.0f64; mat_len];
    let mut lose_mat = vec![0.0f64; mat_len];
    let mut compat_mat = vec![1.0f64; mat_len];

    for (h, hb) in hero_buckets.iter().enumerate() {
        for (o, ob) in opp_buckets.iter().enumerate() {
            let (win_c, lose_c, compat_c) = pairwise_sorted_win_lose_compat(&hb.combos, &ob.combos);
            let cell = h * o_len + o;
            win_mat[cell] = win_c;
            lose_mat[cell] = lose_c;
            compat_mat[cell] = compat_c;
        }
    }

    Some(RiverRanges {
        hero_buckets,
        opp_buckets,
        hero_bases,
        opp_bases,
        hero_reach_init,
        opp_reach_init,
        win_mat,
        lose_mat,
        compat_mat,
    })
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
    let tables = init_decision_node_tables(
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
        children[a as usize] = build_river_node(nodes, &next_game, Some(a), cfg);
    }

    let opp = 1 - cur_p;
    let facing_bet = game.contributions[opp] > game.contributions[cur_p];
    nodes[idx] = RiverNode::Decision {
        player: cur_p,
        facing_bet,
        legal: legal_buf,
        legal_len,
        children,
        regrets: tables.regrets,
        strat_sums: tables.strat_sums,
        opp_locks: tables.opp_locks,
    };
    idx
}

#[derive(Clone, Copy)]
struct RiverSweepCfg {
    player: usize,
    is_hero_sweep: bool,
    has_opp_lock: bool,
    strat_w: f64,
}

fn traverse_river_cfr(
    nodes: &mut [RiverNode],
    ranges: &RiverRanges,
    ws: &mut SolverWorkspace,
    depth: usize,
    node_idx: usize,
    cfg: RiverSweepCfg,
) {
    ws.ensure_depth(depth + 1);
    let h_len = ranges.hero_buckets.len();
    let o_len = ranges.opp_buckets.len();
    let active_len = if cfg.is_hero_sweep { h_len } else { o_len };

    let (dec_player, legal, legal_len, children) = match &nodes[node_idx] {
        RiverNode::Fold { payoffs } => {
            fill_fold_ev_compat(
                &mut ws.frames[depth],
                &ranges.compat_mat,
                h_len,
                o_len,
                cfg.is_hero_sweep,
                payoffs[cfg.player],
            );
            return;
        }
        RiverNode::Showdown {
            p0_contrib,
            p1_contrib,
        } => {
            let (win_pay, lose_pay) = if cfg.player == 0 {
                (*p1_contrib, -*p0_contrib)
            } else {
                (*p0_contrib, -*p1_contrib)
            };
            let (cur_slice, _) = ws.frames.split_at_mut(depth + 1);
            let frame = &mut cur_slice[depth];
            if cfg.is_hero_sweep {
                let opp_r = &frame.cur_opp_reach;
                for (h, ret_slot) in frame.ret_ev.iter_mut().enumerate().take(h_len) {
                    let row_off = h * o_len;
                    let wrow = &ranges.win_mat[row_off..row_off + o_len];
                    let lrow = &ranges.lose_mat[row_off..row_off + o_len];
                    let mut acc = 0.0f64;
                    for o in 0..o_len {
                        acc += opp_r[o] * (wrow[o] * win_pay + lrow[o] * lose_pay);
                    }
                    *ret_slot = acc;
                }
            } else {
                let hero_r = &frame.cur_hero_reach;
                for (o, ret_slot) in frame.ret_ev.iter_mut().enumerate().take(o_len) {
                    let mut acc = 0.0f64;
                    for (h, &hw) in hero_r.iter().enumerate().take(h_len) {
                        let cell = h * o_len + o;
                        acc += hw
                            * (ranges.lose_mat[cell] * win_pay + ranges.win_mat[cell] * lose_pay);
                    }
                    *ret_slot = acc;
                }
            }
            return;
        }
        RiverNode::Decision {
            player,
            facing_bet,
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
                    let (fold_m, raise_m) = opp_locks[i];
                    apply_opponent_node_lock_weights(
                        &mut st,
                        *facing_bet,
                        Some(ranges.opp_bases[i] as usize),
                        fold_m,
                        raise_m,
                        act_slice,
                    );
                }
                strats[i] = st;
            }
            (*player, *legal, *legal_len, *children)
        }
    };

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
            traverse_river_cfr(nodes, ranges, ws, depth + 1, children[act], cfg);
            let (cur_slice, next_slice) = ws.frames.split_at_mut(depth + 1);
            cur_slice[depth].child_evs[k][..active_len]
                .copy_from_slice(&next_slice[0].ret_ev[..active_len]);
        }

        if let RiverNode::Decision {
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
                traverse_river_cfr(nodes, ranges, ws, depth + 1, children[act], cfg);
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

fn eval_hero_exact_avg(
    nodes: &[RiverNode],
    ranges: &RiverRanges,
    node_idx: usize,
    opp_reach: &[f64],
    my_player: usize,
    has_opp_lock: bool,
) -> f64 {
    let o_len = ranges.opp_buckets.len();
    match &nodes[node_idx] {
        RiverNode::Fold { payoffs } => {
            let mut compat_mass = 0.0f64;
            for (o, &w) in opp_reach.iter().enumerate().take(o_len) {
                compat_mass += w * ranges.compat_mat[o];
            }
            compat_mass * payoffs[my_player]
        }
        RiverNode::Showdown {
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
                ev += w * (ranges.win_mat[o] * win_pay + ranges.lose_mat[o] * lose_pay);
            }
            ev
        }
        RiverNode::Decision {
            player,
            facing_bet,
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
                            * eval_hero_exact_avg(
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
                let mut total_ev = 0.0f64;
                let mut opp_strats = vec![[0.0f64; HOLDEM_NUM_ACTIONS]; o_len];
                for o in 0..o_len {
                    let mut st = normalize_avg_legal(&strat_sums[o], &regrets[o], act_slice);
                    if has_opp_lock {
                        let (fold_m, raise_m) = opp_locks[o];
                        apply_opponent_node_lock_weights(
                            &mut st,
                            *facing_bet,
                            Some(ranges.opp_bases[o] as usize),
                            fold_m,
                            raise_m,
                            act_slice,
                        );
                    }
                    opp_strats[o] = st;
                }
                for &a in act_slice {
                    let ai = a as usize;
                    let mut sum_w = 0.0f64;
                    for o in 0..o_len {
                        let w = opp_reach[o] * opp_strats[o][ai];
                        next_opp[o] = w;
                        sum_w += w;
                    }
                    if sum_w > 1e-15 {
                        total_ev += eval_hero_exact_avg(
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

/** Runs exact deterministic vectorized CFR+ on a 5-card River subgame. */
pub(super) fn solve_exact_river(
    iter_ctx: &SubgameIterContext<'_>,
    opp_prior_bias: Option<(f64, f64)>,
    opp_profile: Option<OppStreetProfile>,
    blueprint_root_opt: Option<&[f64; HOLDEM_NUM_ACTIONS]>,
    effective_iterations: usize,
    compute_root_evs: bool,
) -> Option<ExactSolveResult> {
    let hero_dist = iter_ctx.hero_reach_opt?;
    let ranges = build_river_ranges(
        *iter_ctx.hole,
        iter_ctx.board,
        iter_ctx.reach_dist,
        hero_dist,
    )?;

    let board_5 = [
        iter_ctx.board[0],
        iter_ctx.board[1],
        iter_ctx.board[2],
        iter_ctx.board[3],
        iter_ctx.board[4],
    ];
    let is_wet_flop = board_5[0].suit == board_5[1].suit
        || board_5[1].suit == board_5[2].suit
        || board_5[0].suit == board_5[2].suit;
    let root_game = TexasHoldemGame {
        hole: [*iter_ctx.hole, *iter_ctx.hole],
        board: Board::from_slice(&board_5),
        deck_remaining: DeckRemaining::from_slice(&[]),
        history: *iter_ctx.hist_rounds,
        contributions: iter_ctx.contributions,
        current_player: iter_ctx.my_player,
        round: ROUND_RIVER,
        raises_this_round: iter_ctx.raises_this_round,
        stack_size: iter_ctx.stack_size,
        terminal: false,
        returns: [0.0, 0.0],
        showdown_outcome: i8::MIN,
        is_wet_flop,
    };

    let cfg = TreeBuildCfg {
        my_player: iter_ctx.my_player,
        ranges: &ranges,
        opp_prior_bias,
        opp_profile,
        blueprint_root_opt,
    };
    let mut nodes = Vec::with_capacity(128);
    build_river_node(&mut nodes, &root_game, None, &cfg);
    if nodes.is_empty() {
        return None;
    }

    let (root_legal, root_legal_len, root_children) = match &nodes[0] {
        RiverNode::Decision {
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
    let river_iters = (effective_iterations / 5).clamp(40, 160);
    let burn_in = river_iters / 4;
    let mut ws = SolverWorkspace::new(ranges.hero_buckets.len(), ranges.opp_buckets.len());

    for t in 0..river_iters {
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
        traverse_river_cfr(
            &mut nodes,
            &ranges,
            &mut ws,
            0,
            0,
            RiverSweepCfg {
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
        traverse_river_cfr(
            &mut nodes,
            &ranges,
            &mut ws,
            0,
            0,
            RiverSweepCfg {
                player: opp_player,
                is_hero_sweep: false,
                has_opp_lock: false,
                strat_w,
            },
        );
    }

    let root_strategy = match &nodes[0] {
        RiverNode::Decision {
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
            root_action_evs[ai] = eval_hero_exact_avg(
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
