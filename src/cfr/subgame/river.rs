/*!
 * Exact Deterministic Vectorized River CFR+ Solver.
 *
 * Compresses opponent and non-clairvoyant hero ranges into compact score-quantile
 * buckets (`<= 16`, with Hero's exact hand preserved in slot 0) and solves the
 * public River betting tree across exact showdown matrices with zero sampling noise.
 */

use super::reach::OpponentReachDistribution;
use super::solver::{OppStreetProfile, SubgameIterContext};
use super::traversal::{
    apply_opponent_node_lock_weights, compute_opponent_node_lock_multipliers,
    filter_subgame_legal_actions_buf,
};
use crate::{
    cfr::{
        abstraction::postflop_equity_bucket_with_score, fallback::get_postflop_fallback_by_bucket,
    },
    game::{
        config::{
            CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, NUM_COMMUNITY_CARDS, RAISE_MIN, ROUND_RIVER,
        },
        holdem::{Board, Card, DeckRemaining, TexasHoldemGame, evaluate_7cards},
    },
};

const PRIOR_REGRET_WEIGHT: f64 = 2.0;
const MAX_RIVER_BUCKETS: usize = 16;

/** Solved deterministic root distribution and per-action EVs for Hero's exact hand on the River. */
pub(super) struct ExactRiverSolve {
    pub root_strategy: [f64; HOLDEM_NUM_ACTIONS],
    pub root_legal: [u8; HOLDEM_NUM_ACTIONS],
    pub root_legal_len: usize,
    pub root_action_evs: [f64; HOLDEM_NUM_ACTIONS],
}

struct RiverBucket {
    base_bucket: u8,
    combos: Vec<(u64, f64)>,
    prefix: Vec<f64>,
}

struct RiverRanges {
    hero_buckets: Vec<RiverBucket>,
    opp_buckets: Vec<RiverBucket>,
    hero_reach_init: Vec<f64>,
    opp_reach_init: Vec<f64>,
    /* Row-major `[hero_bucket * num_opp_buckets + opp_bucket]`. */
    win_mat: Vec<f64>,
    lose_mat: Vec<f64>,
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

struct DepthFrame {
    cur_hero_reach: Vec<f64>,
    cur_opp_reach: Vec<f64>,
    ret_ev: Vec<f64>,
    child_evs: [Vec<f64>; HOLDEM_NUM_ACTIONS],
    node_strats: Vec<[f64; HOLDEM_NUM_ACTIONS]>,
}

impl DepthFrame {
    fn new(h_len: usize, o_len: usize) -> Self {
        let max_len = h_len.max(o_len);
        Self {
            cur_hero_reach: vec![0.0; h_len],
            cur_opp_reach: vec![0.0; o_len],
            ret_ev: vec![0.0; max_len],
            child_evs: std::array::from_fn(|_| vec![0.0; max_len]),
            node_strats: vec![[0.0; HOLDEM_NUM_ACTIONS]; max_len],
        }
    }
}

struct SolverWorkspace {
    frames: Vec<DepthFrame>,
    h_len: usize,
    o_len: usize,
}

impl SolverWorkspace {
    fn new(h_len: usize, o_len: usize) -> Self {
        let frames = (0..12).map(|_| DepthFrame::new(h_len, o_len)).collect();
        Self {
            frames,
            h_len,
            o_len,
        }
    }

    fn ensure_depth(&mut self, depth: usize) {
        while self.frames.len() <= depth {
            self.frames.push(DepthFrame::new(self.h_len, self.o_len));
        }
    }
}

#[inline]
fn same_hole_cards(a: [Card; 2], b: [Card; 2]) -> bool {
    (a[0] == b[0] && a[1] == b[1]) || (a[0] == b[1] && a[1] == b[0])
}

fn finalize_quantile_bucket(
    group: &[(u64, [Card; 2], f64)],
    board_5: &[Card; NUM_COMMUNITY_CARDS],
) -> (RiverBucket, f64) {
    let mut combos: Vec<(u64, f64)> = Vec::with_capacity(group.len());
    let mut best_score = group[0].0;
    let mut best_combo = group[0].1;
    let mut best_w = -1.0f64;
    let mut total_w = 0.0f64;

    for &(score, combo, w) in group {
        combos.push((score, w));
        total_w += w;
        if w > best_w {
            best_w = w;
            best_combo = combo;
            best_score = score;
        }
    }

    let base_bucket = postflop_equity_bucket_with_score(&best_combo, board_5, best_score) as u8;
    let inv = if total_w > 1e-15 { 1.0 / total_w } else { 0.0 };
    let mut prefix = Vec::with_capacity(combos.len() + 1);
    prefix.push(0.0);
    let mut acc = 0.0f64;
    for (_, w) in &mut combos {
        *w *= inv;
        acc += *w;
        prefix.push(acc);
    }
    if let Some(last) = prefix.last_mut() {
        *last = 1.0;
    }

    (
        RiverBucket {
            base_bucket,
            combos,
            prefix,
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

    let mut score_groups: Vec<(u64, [Card; 2], f64)> = Vec::with_capacity(entries.len().min(256));
    let mut total_w = 0.0f64;
    let mut i = 0usize;
    while i < entries.len() {
        let score = entries[i].0;
        let mut rep_combo = entries[i].1;
        let mut rep_w = -1.0f64;
        let mut group_w = 0.0f64;
        while i < entries.len() && entries[i].0 == score {
            let (_, combo, w) = entries[i];
            group_w += w;
            if w > rep_w {
                rep_w = w;
                rep_combo = combo;
            }
            i += 1;
        }
        score_groups.push((score, rep_combo, group_w));
        total_w += group_w;
    }

    let target_w = (total_w / MAX_RIVER_BUCKETS as f64).max(1e-15);
    let mut buckets = Vec::with_capacity(MAX_RIVER_BUCKETS);
    let mut bucket_weights = Vec::with_capacity(MAX_RIVER_BUCKETS);

    let mut start = 0usize;
    let mut cur_w = 0.0f64;
    for idx in 0..score_groups.len() {
        cur_w += score_groups[idx].2;
        let is_last = idx + 1 == score_groups.len();
        let can_split = buckets.len() + 1 < MAX_RIVER_BUCKETS;
        if is_last || (cur_w >= target_w && can_split) {
            let (b, bw) = finalize_quantile_bucket(&score_groups[start..=idx], board_5);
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
        combos: vec![(hero_score, 1.0)],
        prefix: vec![0.0, 1.0],
    });
    hero_reach_init.push(slot0_w);
    hero_buckets.append(&mut other_hero_buckets);
    hero_reach_init.extend(other_hero_weights);

    let hero_total: f64 = hero_reach_init.iter().sum();
    let inv_hero = 1.0 / hero_total.max(1e-12);
    for w in &mut hero_reach_init {
        *w *= inv_hero;
    }

    let h_len = hero_buckets.len();
    let o_len = opp_buckets.len();
    let mut win_mat = vec![0.0f64; h_len * o_len];
    let mut lose_mat = vec![0.0f64; h_len * o_len];

    for (h, hb) in hero_buckets.iter().enumerate() {
        for (o, ob) in opp_buckets.iter().enumerate() {
            let mut less = 0usize;
            let mut le = 0usize;
            let mut win = 0.0f64;
            let mut tie = 0.0f64;
            for &(sh, wh) in &hb.combos {
                while less < ob.combos.len() && ob.combos[less].0 < sh {
                    less += 1;
                }
                if le < less {
                    le = less;
                }
                while le < ob.combos.len() && ob.combos[le].0 <= sh {
                    le += 1;
                }
                win += wh * ob.prefix[less];
                tie += wh * (ob.prefix[le] - ob.prefix[less]);
            }
            let win_c = win.clamp(0.0, 1.0);
            let lose_c = (1.0 - win_c - tie).clamp(0.0, 1.0);
            let cell = h * o_len + o;
            win_mat[cell] = win_c;
            lose_mat[cell] = lose_c;
        }
    }

    Some(RiverRanges {
        hero_buckets,
        opp_buckets,
        hero_reach_init,
        opp_reach_init,
        win_mat,
        lose_mat,
    })
}

#[inline]
fn regret_match_legal(
    regrets: &[f64; HOLDEM_NUM_ACTIONS],
    legal: &[u8],
) -> [f64; HOLDEM_NUM_ACTIONS] {
    let mut strat = [0.0f64; HOLDEM_NUM_ACTIONS];
    let mut sum = 0.0f64;
    for &a in legal {
        let pos = regrets[a as usize].max(0.0);
        strat[a as usize] = pos;
        sum += pos;
    }
    if sum > 1e-12 {
        let inv = 1.0 / sum;
        for &a in legal {
            strat[a as usize] *= inv;
        }
    } else if !legal.is_empty() {
        let u = 1.0 / legal.len() as f64;
        for &a in legal {
            strat[a as usize] = u;
        }
    }
    strat
}

#[inline]
fn normalize_avg_legal(
    strat_sum: &[f64; HOLDEM_NUM_ACTIONS],
    regrets: &[f64; HOLDEM_NUM_ACTIONS],
    legal: &[u8],
) -> [f64; HOLDEM_NUM_ACTIONS] {
    let mut out = [0.0f64; HOLDEM_NUM_ACTIONS];
    let mut sum = 0.0f64;
    for &a in legal {
        let v = strat_sum[a as usize].max(0.0);
        out[a as usize] = v;
        sum += v;
    }
    if sum > 1e-12 {
        let inv = 1.0 / sum;
        for &a in legal {
            out[a as usize] *= inv;
        }
        out
    } else {
        regret_match_legal(regrets, legal)
    }
}

struct TreeBuildCfg<'a> {
    my_player: usize,
    ranges: &'a RiverRanges,
    opp_prior_bias: Option<(f64, f64)>,
    opp_profile: Option<OppStreetProfile>,
    blueprint_root_opt: Option<&'a [f64; HOLDEM_NUM_ACTIONS]>,
}

#[inline]
fn filter_river_tree_actions_buf(
    game: &TexasHoldemGame,
    cur_p: usize,
    is_root: bool,
    buf: &mut [u8; HOLDEM_NUM_ACTIONS],
) -> usize {
    let len = filter_subgame_legal_actions_buf(game, cur_p, buf);
    if is_root || game.raises_this_round < 2 || len <= 3 {
        return len;
    }
    let src = *buf;
    let mut out_len = 0usize;
    let mut max_raise: Option<u8> = None;
    for &a in &src[..len] {
        if a == FOLD || a == CALL_CHECK {
            buf[out_len] = a;
            out_len += 1;
        } else if a >= RAISE_MIN {
            max_raise = Some(max_raise.map_or(a, |prev| prev.max(a)));
        }
    }
    if let Some(mr) = max_raise {
        buf[out_len] = mr;
        out_len += 1;
    }
    out_len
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
    let legal_len = filter_river_tree_actions_buf(game, cur_p, is_root, &mut legal_buf);
    if legal_len == 0 {
        nodes.push(RiverNode::Showdown {
            p0_contrib: game.contributions[0] as f64,
            p1_contrib: game.contributions[1] as f64,
        });
        return idx;
    }

    let legal = &legal_buf[..legal_len];
    let opp = 1 - cur_p;
    let to_call = (game.contributions[opp] - game.contributions[cur_p]).max(0);
    let pot = game.contributions[0] + game.contributions[1];
    let facing_bet = to_call > 0;

    let (regrets, strat_sums, opp_locks) = if cur_p == cfg.my_player {
        let h_len = cfg.ranges.hero_buckets.len();
        let mut regs = Vec::with_capacity(h_len);
        for (h, hb) in cfg.ranges.hero_buckets.iter().enumerate() {
            let prior = if is_root
                && h == 0
                && let Some(bp) = cfg.blueprint_root_opt
            {
                let mut arr = [0.0f64; HOLDEM_NUM_ACTIONS];
                let mut s = 0.0f64;
                for &a in legal {
                    let v = bp[a as usize].max(0.0);
                    arr[a as usize] = v;
                    s += v;
                }
                if s > 1e-12 {
                    for &a in legal {
                        arr[a as usize] /= s;
                    }
                    arr
                } else {
                    get_postflop_fallback_by_bucket(
                        hb.base_bucket as usize,
                        ROUND_RIVER,
                        to_call,
                        pot,
                        legal,
                    )
                }
            } else {
                get_postflop_fallback_by_bucket(
                    hb.base_bucket as usize,
                    ROUND_RIVER,
                    to_call,
                    pot,
                    legal,
                )
            };
            let mut r = [0.0f64; HOLDEM_NUM_ACTIONS];
            for &a in legal {
                r[a as usize] = prior[a as usize] * PRIOR_REGRET_WEIGHT;
            }
            regs.push(r);
        }
        (regs, vec![[0.0f64; HOLDEM_NUM_ACTIONS]; h_len], Vec::new())
    } else {
        let o_len = cfg.ranges.opp_buckets.len();
        let mut regs = Vec::with_capacity(o_len);
        let mut locks = Vec::with_capacity(o_len);
        for ob in &cfg.ranges.opp_buckets {
            let base_b = ob.base_bucket as usize;
            let prior = get_postflop_fallback_by_bucket(base_b, ROUND_RIVER, to_call, pot, legal);
            let mut r = [0.0f64; HOLDEM_NUM_ACTIONS];
            for &a in legal {
                r[a as usize] = prior[a as usize] * PRIOR_REGRET_WEIGHT;
            }
            regs.push(r);
            locks.push(compute_opponent_node_lock_multipliers(
                game,
                facing_bet,
                Some(base_b),
                cfg.opp_prior_bias,
                cfg.opp_profile,
            ));
        }
        (regs, vec![[0.0f64; HOLDEM_NUM_ACTIONS]; o_len], locks)
    };

    nodes.push(RiverNode::Fold {
        payoffs: [0.0, 0.0],
    });
    let mut children = [0usize; HOLDEM_NUM_ACTIONS];
    for &a in legal {
        let next_game = game.apply_action(a);
        children[a as usize] = build_river_node(nodes, &next_game, Some(a), cfg);
    }

    nodes[idx] = RiverNode::Decision {
        player: cur_p,
        facing_bet,
        legal: legal_buf,
        legal_len,
        children,
        regrets,
        strat_sums,
        opp_locks,
    };
    idx
}

#[derive(Clone, Copy)]
struct HeroSweepCfg {
    my_player: usize,
    has_opp_lock: bool,
    strat_w: f64,
}

fn traverse_hero(
    nodes: &mut [RiverNode],
    ranges: &RiverRanges,
    ws: &mut SolverWorkspace,
    depth: usize,
    node_idx: usize,
    cfg: HeroSweepCfg,
) {
    ws.ensure_depth(depth + 1);
    let h_len = ranges.hero_buckets.len();
    let o_len = ranges.opp_buckets.len();
    let my_player = cfg.my_player;
    let has_opp_lock = cfg.has_opp_lock;
    let strat_w = cfg.strat_w;

    let (player, legal, legal_len, children) = match &nodes[node_idx] {
        RiverNode::Fold { payoffs } => {
            let sum_opp: f64 = ws.frames[depth].cur_opp_reach.iter().sum();
            let pay = sum_opp * payoffs[my_player];
            ws.frames[depth].ret_ev[..h_len].fill(pay);
            return;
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
            let (cur_slice, _) = ws.frames.split_at_mut(depth + 1);
            let frame = &mut cur_slice[depth];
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
            if *player == my_player {
                for h in 0..h_len {
                    strats[h] = regret_match_legal(&regrets[h], act_slice);
                }
            } else {
                for o in 0..o_len {
                    let mut st = regret_match_legal(&regrets[o], act_slice);
                    if has_opp_lock {
                        let (fold_m, raise_m) = opp_locks[o];
                        apply_opponent_node_lock_weights(
                            &mut st,
                            *facing_bet,
                            Some(ranges.opp_buckets[o].base_bucket as usize),
                            fold_m,
                            raise_m,
                            act_slice,
                        );
                    }
                    strats[o] = st;
                }
            }
            (*player, *legal, *legal_len, *children)
        }
    };

    if player == my_player {
        for k in 0..legal_len {
            let act = legal[k] as usize;
            {
                let (cur_slice, next_slice) = ws.frames.split_at_mut(depth + 1);
                let cur = &cur_slice[depth];
                let next = &mut next_slice[0];
                for h in 0..h_len {
                    next.cur_hero_reach[h] = cur.cur_hero_reach[h] * cur.node_strats[h][act];
                }
                next.cur_opp_reach.copy_from_slice(&cur.cur_opp_reach);
            }
            traverse_hero(nodes, ranges, ws, depth + 1, children[act], cfg);
            let (cur_slice, next_slice) = ws.frames.split_at_mut(depth + 1);
            let cur = &mut cur_slice[depth];
            let next = &next_slice[0];
            cur.child_evs[k][..h_len].copy_from_slice(&next.ret_ev[..h_len]);
        }

        let frame = &mut ws.frames[depth];
        if let RiverNode::Decision {
            regrets,
            strat_sums,
            ..
        } = &mut nodes[node_idx]
        {
            for h in 0..h_len {
                let st = &frame.node_strats[h];
                let mut node_ev = 0.0f64;
                for (k, &a) in legal.iter().enumerate().take(legal_len) {
                    node_ev += st[a as usize] * frame.child_evs[k][h];
                }
                frame.ret_ev[h] = node_ev;

                let r_row = &mut regrets[h];
                let mut mask_reg = [false; HOLDEM_NUM_ACTIONS];
                for (k, &a) in legal.iter().enumerate().take(legal_len) {
                    let ai = a as usize;
                    mask_reg[ai] = true;
                    r_row[ai] = (r_row[ai] + frame.child_evs[k][h] - node_ev).max(0.0);
                }
                for (ai, flag) in mask_reg.iter().enumerate() {
                    if !flag {
                        r_row[ai] = 0.0;
                    }
                }

                if strat_w > 0.0 {
                    let weight = strat_w * frame.cur_hero_reach[h];
                    let s_row = &mut strat_sums[h];
                    for &a in &legal[..legal_len] {
                        let ai = a as usize;
                        s_row[ai] += weight * st[ai];
                    }
                }
            }
        }
    } else {
        ws.frames[depth].ret_ev[..h_len].fill(0.0);
        for &a in &legal[..legal_len] {
            let act = a as usize;
            let mut branch_opp = 0.0f64;
            {
                let (cur_slice, next_slice) = ws.frames.split_at_mut(depth + 1);
                let cur = &cur_slice[depth];
                let next = &mut next_slice[0];
                for o in 0..o_len {
                    let w = cur.cur_opp_reach[o] * cur.node_strats[o][act];
                    next.cur_opp_reach[o] = w;
                    branch_opp += w;
                }
                if branch_opp > 1e-15 {
                    next.cur_hero_reach.copy_from_slice(&cur.cur_hero_reach);
                }
            }
            if branch_opp > 1e-15 {
                traverse_hero(nodes, ranges, ws, depth + 1, children[act], cfg);
                let (cur_slice, next_slice) = ws.frames.split_at_mut(depth + 1);
                let cur = &mut cur_slice[depth];
                let next = &next_slice[0];
                for h in 0..h_len {
                    cur.ret_ev[h] += next.ret_ev[h];
                }
            }
        }
    }
}

fn traverse_opp(
    nodes: &mut [RiverNode],
    ranges: &RiverRanges,
    ws: &mut SolverWorkspace,
    depth: usize,
    node_idx: usize,
    opp_player: usize,
    strat_w: f64,
) {
    ws.ensure_depth(depth + 1);
    let h_len = ranges.hero_buckets.len();
    let o_len = ranges.opp_buckets.len();

    let (player, legal, legal_len, children) = match &nodes[node_idx] {
        RiverNode::Fold { payoffs } => {
            let sum_hero: f64 = ws.frames[depth].cur_hero_reach.iter().sum();
            let pay = sum_hero * payoffs[opp_player];
            ws.frames[depth].ret_ev[..o_len].fill(pay);
            return;
        }
        RiverNode::Showdown {
            p0_contrib,
            p1_contrib,
        } => {
            let (opp_win_pay, opp_lose_pay) = if opp_player == 0 {
                (*p1_contrib, -*p0_contrib)
            } else {
                (*p0_contrib, -*p1_contrib)
            };
            let (cur_slice, _) = ws.frames.split_at_mut(depth + 1);
            let frame = &mut cur_slice[depth];
            let hero_r = &frame.cur_hero_reach;
            for (o, ret_slot) in frame.ret_ev.iter_mut().enumerate().take(o_len) {
                let mut acc = 0.0f64;
                for (h, &hw) in hero_r.iter().enumerate().take(h_len) {
                    let cell = h * o_len + o;
                    acc += hw
                        * (ranges.lose_mat[cell] * opp_win_pay
                            + ranges.win_mat[cell] * opp_lose_pay);
                }
                *ret_slot = acc;
            }
            return;
        }
        RiverNode::Decision {
            player,
            legal,
            legal_len,
            children,
            regrets,
            ..
        } => {
            let act_slice = &legal[..*legal_len];
            let count = if *player == opp_player { o_len } else { h_len };
            let strats = &mut ws.frames[depth].node_strats;
            for i in 0..count {
                strats[i] = regret_match_legal(&regrets[i], act_slice);
            }
            (*player, *legal, *legal_len, *children)
        }
    };

    if player == opp_player {
        for k in 0..legal_len {
            let act = legal[k] as usize;
            {
                let (cur_slice, next_slice) = ws.frames.split_at_mut(depth + 1);
                let cur = &cur_slice[depth];
                let next = &mut next_slice[0];
                for o in 0..o_len {
                    next.cur_opp_reach[o] = cur.cur_opp_reach[o] * cur.node_strats[o][act];
                }
                next.cur_hero_reach.copy_from_slice(&cur.cur_hero_reach);
            }
            traverse_opp(
                nodes,
                ranges,
                ws,
                depth + 1,
                children[act],
                opp_player,
                strat_w,
            );
            let (cur_slice, next_slice) = ws.frames.split_at_mut(depth + 1);
            let cur = &mut cur_slice[depth];
            let next = &next_slice[0];
            cur.child_evs[k][..o_len].copy_from_slice(&next.ret_ev[..o_len]);
        }

        let frame = &mut ws.frames[depth];
        if let RiverNode::Decision {
            regrets,
            strat_sums,
            ..
        } = &mut nodes[node_idx]
        {
            for o in 0..o_len {
                let st = &frame.node_strats[o];
                let mut node_ev = 0.0f64;
                for (k, &a) in legal.iter().enumerate().take(legal_len) {
                    node_ev += st[a as usize] * frame.child_evs[k][o];
                }
                frame.ret_ev[o] = node_ev;

                let r_row = &mut regrets[o];
                let mut mask_reg = [false; HOLDEM_NUM_ACTIONS];
                for (k, &a) in legal.iter().enumerate().take(legal_len) {
                    let ai = a as usize;
                    mask_reg[ai] = true;
                    r_row[ai] = (r_row[ai] + frame.child_evs[k][o] - node_ev).max(0.0);
                }
                for (ai, flag) in mask_reg.iter().enumerate() {
                    if !flag {
                        r_row[ai] = 0.0;
                    }
                }

                if strat_w > 0.0 {
                    let weight = strat_w * frame.cur_opp_reach[o];
                    let s_row = &mut strat_sums[o];
                    for &a in &legal[..legal_len] {
                        let ai = a as usize;
                        s_row[ai] += weight * st[ai];
                    }
                }
            }
        }
    } else {
        ws.frames[depth].ret_ev[..o_len].fill(0.0);
        for &a in &legal[..legal_len] {
            let act = a as usize;
            let mut branch_hero = 0.0f64;
            {
                let (cur_slice, next_slice) = ws.frames.split_at_mut(depth + 1);
                let cur = &cur_slice[depth];
                let next = &mut next_slice[0];
                for h in 0..h_len {
                    let w = cur.cur_hero_reach[h] * cur.node_strats[h][act];
                    next.cur_hero_reach[h] = w;
                    branch_hero += w;
                }
                if branch_hero > 1e-15 {
                    next.cur_opp_reach.copy_from_slice(&cur.cur_opp_reach);
                }
            }
            if branch_hero > 1e-15 {
                traverse_opp(
                    nodes,
                    ranges,
                    ws,
                    depth + 1,
                    children[act],
                    opp_player,
                    strat_w,
                );
                let (cur_slice, next_slice) = ws.frames.split_at_mut(depth + 1);
                let cur = &mut cur_slice[depth];
                let next = &next_slice[0];
                for o in 0..o_len {
                    cur.ret_ev[o] += next.ret_ev[o];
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
            let sum_opp: f64 = opp_reach.iter().sum();
            sum_opp * payoffs[my_player]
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
            for o in 0..o_len {
                ev += opp_reach[o] * (ranges.win_mat[o] * win_pay + ranges.lose_mat[o] * lose_pay);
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
                            Some(ranges.opp_buckets[o].base_bucket as usize),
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
) -> Option<ExactRiverSolve> {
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
            return Some(ExactRiverSolve {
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
        traverse_hero(
            &mut nodes,
            &ranges,
            &mut ws,
            0,
            0,
            HeroSweepCfg {
                my_player: iter_ctx.my_player,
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
        traverse_opp(&mut nodes, &ranges, &mut ws, 0, 0, opp_player, strat_w);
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

    Some(ExactRiverSolve {
        root_strategy,
        root_legal,
        root_legal_len,
        root_action_evs,
    })
}
