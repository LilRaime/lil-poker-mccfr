/*!
 * Shared Vectorized CFR+ Sweep Engine, Node Traits, and Driver Primitives
 * for Exact Deterministic River, Turn, and Flop Solvers.
 */

use super::exact_common::{
    DecisionTables, ExactSolveResult, normalize_avg_legal, regret_match_legal,
};
use super::traversal::apply_opponent_node_lock_weights;
use crate::game::config::{CALL_CHECK, HOLDEM_NUM_ACTIONS};

/** Per-depth scratch buffers reused across CFR+ iterations with zero per-node heap allocations. */
pub(super) struct DepthFrame {
    pub(super) cur_hero_reach: Vec<f64>,
    pub(super) cur_opp_reach: Vec<f64>,
    pub(super) ret_ev: Vec<f64>,
    pub(super) child_evs: [Vec<f64>; HOLDEM_NUM_ACTIONS],
    pub(super) node_strats: Vec<[f64; HOLDEM_NUM_ACTIONS]>,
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

/** Preallocated workspace indexed by tree depth across exact CFR+ traversals. */
pub(super) struct SolverWorkspace {
    pub(super) frames: Vec<DepthFrame>,
    h_len: usize,
    o_len: usize,
}

impl SolverWorkspace {
    pub(super) fn new(h_len: usize, o_len: usize) -> Self {
        let frames = (0..12).map(|_| DepthFrame::new(h_len, o_len)).collect();
        Self {
            frames,
            h_len,
            o_len,
        }
    }

    pub(super) fn ensure_depth(&mut self, depth: usize) {
        while self.frames.len() <= depth {
            self.frames.push(DepthFrame::new(self.h_len, self.o_len));
        }
    }
}

/** Sweep configuration passed down exact CFR+ tree traversals. */
#[derive(Clone, Copy)]
pub(super) struct ExactSweepCfg {
    pub player: usize,
    pub is_hero_sweep: bool,
    pub has_opp_lock: bool,
    pub strat_w: f64,
}

/** Common decision-node state shared by River, Turn, and Flop exact game trees. */
#[derive(Clone)]
pub(super) struct ExactDecisionData {
    pub player: usize,
    pub facing_bet: bool,
    pub legal: [u8; HOLDEM_NUM_ACTIONS],
    pub legal_len: usize,
    pub children: [usize; HOLDEM_NUM_ACTIONS],
    pub regrets: Vec<[f64; HOLDEM_NUM_ACTIONS]>,
    pub strat_sums: Vec<[f64; HOLDEM_NUM_ACTIONS]>,
    pub opp_locks: Vec<(f64, f64)>,
}

impl ExactDecisionData {
    pub(super) fn from_tables(
        player: usize,
        facing_bet: bool,
        legal: [u8; HOLDEM_NUM_ACTIONS],
        legal_len: usize,
        children: [usize; HOLDEM_NUM_ACTIONS],
        tables: DecisionTables,
    ) -> Self {
        Self {
            player,
            facing_bet,
            legal,
            legal_len,
            children,
            regrets: tables.regrets,
            strat_sums: tables.strat_sums,
            opp_locks: tables.opp_locks,
        }
    }
}

/** Node accessor trait enabling shared static-dispatch decision traversal and root extraction. */
pub(super) trait ExactDecisionNode {
    fn decision(&self) -> Option<&ExactDecisionData>;
    fn decision_mut(&mut self) -> Option<&mut ExactDecisionData>;
}

/** Per-step arguments for `traverse_exact_decision`. */
#[derive(Clone, Copy)]
pub(super) struct ExactStep {
    pub depth: usize,
    pub node_idx: usize,
    pub h_len: usize,
    pub o_len: usize,
    pub cfg: ExactSweepCfg,
}

/** Driver settings for running deterministic CFR+ sweeps and optional root EV evaluation. */
pub(super) struct ExactDriverCfg<'a> {
    pub hero_reach_init: &'a [f64],
    pub opp_reach_init: &'a [f64],
    pub my_player: usize,
    pub has_opp_lock: bool,
    pub num_iters: usize,
    pub compute_root_evs: bool,
}

#[inline]
pub(super) fn cfr_plus_decision_update(
    frame: &mut DepthFrame,
    regrets: &mut [[f64; HOLDEM_NUM_ACTIONS]],
    strat_sums: &mut [[f64; HOLDEM_NUM_ACTIONS]],
    reach_is_hero: bool,
    active_len: usize,
    legal: &[u8],
    strat_w: f64,
) {
    let reach_slice = if reach_is_hero {
        &frame.cur_hero_reach
    } else {
        &frame.cur_opp_reach
    };
    for i in 0..active_len {
        let st = &frame.node_strats[i];
        let mut node_ev = 0.0f64;
        for (k, &a) in legal.iter().enumerate() {
            node_ev += st[a as usize] * frame.child_evs[k][i];
        }
        frame.ret_ev[i] = node_ev;

        let r_row = &mut regrets[i];
        let mut mask_reg = [false; HOLDEM_NUM_ACTIONS];
        for (k, &a) in legal.iter().enumerate() {
            let ai = a as usize;
            mask_reg[ai] = true;
            r_row[ai] = (r_row[ai] + frame.child_evs[k][i] - node_ev).max(0.0);
        }
        for (ai, &flag) in mask_reg.iter().enumerate() {
            if !flag {
                r_row[ai] = 0.0;
            }
        }

        if strat_w > 0.0 {
            let weight = strat_w * reach_slice[i];
            let s_row = &mut strat_sums[i];
            for &a in legal {
                let ai = a as usize;
                s_row[ai] += weight * st[ai];
            }
        }
    }
}

#[inline]
pub(super) fn fill_fold_ev_compat(
    frame: &mut DepthFrame,
    compat_mat: &[f64],
    h_len: usize,
    o_len: usize,
    is_hero_sweep: bool,
    payoff: f64,
) {
    if is_hero_sweep {
        let opp_r = &frame.cur_opp_reach;
        for (h, slot) in frame.ret_ev.iter_mut().enumerate().take(h_len) {
            let row = &compat_mat[h * o_len..(h + 1) * o_len];
            let mut compat_mass = 0.0f64;
            for o in 0..o_len {
                compat_mass += opp_r[o] * row[o];
            }
            *slot = compat_mass * payoff;
        }
    } else {
        let hero_r = &frame.cur_hero_reach;
        for (o, slot) in frame.ret_ev.iter_mut().enumerate().take(o_len) {
            let mut compat_mass = 0.0f64;
            for (h, &hw) in hero_r.iter().enumerate().take(h_len) {
                compat_mass += hw * compat_mat[h * o_len + o];
            }
            *slot = compat_mass * payoff;
        }
    }
}

#[inline]
pub(super) fn fill_showdown_ev(
    frame: &mut DepthFrame,
    win_mat: &[f64],
    lose_mat: &[f64],
    counts: (usize, usize),
    contribs: (f64, f64),
    cfg: ExactSweepCfg,
) {
    let (h_len, o_len) = counts;
    let (p0_c, p1_c) = contribs;
    let (win_pay, lose_pay) = if cfg.player == 0 {
        (p1_c, -p0_c)
    } else {
        (p0_c, -p1_c)
    };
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
fn populate_decision_strats(
    data: &ExactDecisionData,
    opp_bases: &[u8],
    counts: (usize, usize),
    cfg: ExactSweepCfg,
    node_strats: &mut [[f64; HOLDEM_NUM_ACTIONS]],
) {
    let act_slice = &data.legal[..data.legal_len];
    let (h_len, o_len) = counts;
    let count = if (data.player == cfg.player) == cfg.is_hero_sweep {
        h_len
    } else {
        o_len
    };
    let is_opp_node = (data.player != cfg.player) == cfg.is_hero_sweep;
    for i in 0..count {
        let mut st = regret_match_legal(&data.regrets[i], act_slice);
        if cfg.is_hero_sweep && is_opp_node && cfg.has_opp_lock {
            let (fold_m, raise_m) = data.opp_locks[i];
            apply_opponent_node_lock_weights(
                &mut st,
                data.facing_bet,
                Some(opp_bases[i] as usize),
                fold_m,
                raise_m,
                act_slice,
            );
        }
        node_strats[i] = st;
    }
}

#[inline]
pub(super) fn traverse_exact_decision<N: ExactDecisionNode>(
    nodes: &mut [N],
    ws: &mut SolverWorkspace,
    step: ExactStep,
    opp_bases: &[u8],
    mut visit_child: impl FnMut(&mut [N], &mut SolverWorkspace, usize, usize),
) {
    let Some((dec_player, legal, legal_len, children)) =
        nodes[step.node_idx].decision().map(|data| {
            populate_decision_strats(
                data,
                opp_bases,
                (step.h_len, step.o_len),
                step.cfg,
                &mut ws.frames[step.depth].node_strats,
            );
            (data.player, data.legal, data.legal_len, data.children)
        })
    else {
        return;
    };

    let active_len = if step.cfg.is_hero_sweep {
        step.h_len
    } else {
        step.o_len
    };
    if dec_player == step.cfg.player {
        for (k, &a) in legal.iter().enumerate().take(legal_len) {
            let act = a as usize;
            {
                let (cur_slice, next_slice) = ws.frames.split_at_mut(step.depth + 1);
                let cur = &cur_slice[step.depth];
                let next = &mut next_slice[0];
                if step.cfg.is_hero_sweep {
                    for h in 0..step.h_len {
                        next.cur_hero_reach[h] = cur.cur_hero_reach[h] * cur.node_strats[h][act];
                    }
                    next.cur_opp_reach.copy_from_slice(&cur.cur_opp_reach);
                } else {
                    for o in 0..step.o_len {
                        next.cur_opp_reach[o] = cur.cur_opp_reach[o] * cur.node_strats[o][act];
                    }
                    next.cur_hero_reach.copy_from_slice(&cur.cur_hero_reach);
                }
            }
            visit_child(nodes, ws, step.depth + 1, children[act]);
            let (cur_slice, next_slice) = ws.frames.split_at_mut(step.depth + 1);
            cur_slice[step.depth].child_evs[k][..active_len]
                .copy_from_slice(&next_slice[0].ret_ev[..active_len]);
        }

        if let Some(data) = nodes[step.node_idx].decision_mut() {
            cfr_plus_decision_update(
                &mut ws.frames[step.depth],
                &mut data.regrets,
                &mut data.strat_sums,
                step.cfg.is_hero_sweep,
                active_len,
                &legal[..legal_len],
                step.cfg.strat_w,
            );
        }
    } else {
        ws.frames[step.depth].ret_ev[..active_len].fill(0.0);
        for &a in &legal[..legal_len] {
            let act = a as usize;
            let mut branch_mass = 0.0f64;
            {
                let (cur_slice, next_slice) = ws.frames.split_at_mut(step.depth + 1);
                let cur = &cur_slice[step.depth];
                let next = &mut next_slice[0];
                if step.cfg.is_hero_sweep {
                    for o in 0..step.o_len {
                        let w = cur.cur_opp_reach[o] * cur.node_strats[o][act];
                        next.cur_opp_reach[o] = w;
                        branch_mass += w;
                    }
                    if branch_mass > 1e-15 {
                        next.cur_hero_reach.copy_from_slice(&cur.cur_hero_reach);
                    }
                } else {
                    for h in 0..step.h_len {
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
                visit_child(nodes, ws, step.depth + 1, children[act]);
                let (cur_slice, next_slice) = ws.frames.split_at_mut(step.depth + 1);
                let cur = &mut cur_slice[step.depth];
                let next = &next_slice[0];
                for i in 0..active_len {
                    cur.ret_ev[i] += next.ret_ev[i];
                }
            }
        }
    }
}

#[inline]
pub(super) fn traverse_chance_branches<N>(
    nodes: &mut [N],
    ws: &mut SolverWorkspace,
    depth: usize,
    active_len: usize,
    branches: &[(usize, f64)],
    mut visit_child: impl FnMut(&mut [N], &mut SolverWorkspace, usize, usize),
) {
    ws.frames[depth].ret_ev[..active_len].fill(0.0);
    for &(child_idx, prob) in branches {
        {
            let (cur_slice, next_slice) = ws.frames.split_at_mut(depth + 1);
            next_slice[0]
                .cur_hero_reach
                .copy_from_slice(&cur_slice[depth].cur_hero_reach);
            next_slice[0]
                .cur_opp_reach
                .copy_from_slice(&cur_slice[depth].cur_opp_reach);
        }
        visit_child(nodes, ws, depth + 1, child_idx);
        let (cur_slice, next_slice) = ws.frames.split_at_mut(depth + 1);
        let cur = &mut cur_slice[depth];
        let next = &next_slice[0];
        for i in 0..active_len {
            cur.ret_ev[i] += prob * next.ret_ev[i];
        }
    }
}

#[inline]
pub(super) fn eval_fold_avg(opp_reach: &[f64], compat_mat: &[f64], payoff: f64) -> f64 {
    let mut compat_mass = 0.0f64;
    for (o, &w) in opp_reach.iter().enumerate() {
        compat_mass += w * compat_mat[o];
    }
    compat_mass * payoff
}

#[inline]
pub(super) fn eval_showdown_avg(
    opp_reach: &[f64],
    win_mat: &[f64],
    lose_mat: &[f64],
    contribs: (f64, f64),
    my_player: usize,
) -> f64 {
    let (p0_contrib, p1_contrib) = contribs;
    let (win_pay, lose_pay) = if my_player == 0 {
        (p1_contrib, -p0_contrib)
    } else {
        (p0_contrib, -p1_contrib)
    };
    let mut ev = 0.0f64;
    for (o, &w) in opp_reach.iter().enumerate() {
        ev += w * (win_mat[o] * win_pay + lose_mat[o] * lose_pay);
    }
    ev
}

pub(super) fn eval_exact_decision_avg(
    data: &ExactDecisionData,
    opp_bases: &[u8],
    opp_reach: &[f64],
    my_player: usize,
    has_opp_lock: bool,
    mut eval_child: impl FnMut(usize, &[f64]) -> f64,
) -> f64 {
    let o_len = opp_reach.len();
    let act_slice = &data.legal[..data.legal_len];
    if data.player == my_player {
        let st = normalize_avg_legal(&data.strat_sums[0], &data.regrets[0], act_slice);
        let mut ev = 0.0f64;
        for &a in act_slice {
            let ai = a as usize;
            if st[ai] > 1e-12 {
                ev += st[ai] * eval_child(data.children[ai], opp_reach);
            }
        }
        ev
    } else {
        let mut next_opp = vec![0.0f64; o_len];
        let mut opp_strats = vec![[0.0f64; HOLDEM_NUM_ACTIONS]; o_len];
        for o in 0..o_len {
            let mut st = normalize_avg_legal(&data.strat_sums[o], &data.regrets[o], act_slice);
            if has_opp_lock {
                let (fold_m, raise_m) = data.opp_locks[o];
                apply_opponent_node_lock_weights(
                    &mut st,
                    data.facing_bet,
                    Some(opp_bases[o] as usize),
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
                total_ev += eval_child(data.children[ai], &next_opp);
            }
        }
        total_ev
    }
}

pub(super) fn run_exact_cfr_driver<N: ExactDecisionNode>(
    nodes: &mut [N],
    cfg: &ExactDriverCfg<'_>,
    mut traverse_root: impl FnMut(&mut [N], &mut SolverWorkspace, ExactSweepCfg),
    mut eval_child: impl FnMut(&[N], usize) -> f64,
) -> Option<ExactSolveResult> {
    if nodes.is_empty() {
        return None;
    }

    let (root_legal, root_legal_len, root_children) = match nodes[0].decision() {
        Some(data) => (data.legal, data.legal_len, data.children),
        None => {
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

    let opp_player = 1 - cfg.my_player;
    let burn_in = cfg.num_iters / 4;
    let mut ws = SolverWorkspace::new(cfg.hero_reach_init.len(), cfg.opp_reach_init.len());

    for t in 0..cfg.num_iters {
        let strat_w = if t >= burn_in {
            (t - burn_in + 1) as f64
        } else {
            0.0
        };
        ws.frames[0]
            .cur_hero_reach
            .copy_from_slice(cfg.hero_reach_init);
        ws.frames[0]
            .cur_opp_reach
            .copy_from_slice(cfg.opp_reach_init);
        traverse_root(
            nodes,
            &mut ws,
            ExactSweepCfg {
                player: cfg.my_player,
                is_hero_sweep: true,
                has_opp_lock: cfg.has_opp_lock,
                strat_w,
            },
        );

        ws.frames[0]
            .cur_hero_reach
            .copy_from_slice(cfg.hero_reach_init);
        ws.frames[0]
            .cur_opp_reach
            .copy_from_slice(cfg.opp_reach_init);
        traverse_root(
            nodes,
            &mut ws,
            ExactSweepCfg {
                player: opp_player,
                is_hero_sweep: false,
                has_opp_lock: false,
                strat_w,
            },
        );
    }

    let root_strategy = match nodes[0].decision() {
        Some(data) => normalize_avg_legal(
            &data.strat_sums[0],
            &data.regrets[0],
            &data.legal[..data.legal_len],
        ),
        None => [0.0; HOLDEM_NUM_ACTIONS],
    };

    let mut root_action_evs = [0.0f64; HOLDEM_NUM_ACTIONS];
    if cfg.compute_root_evs {
        for &a in &root_legal[..root_legal_len] {
            let ai = a as usize;
            root_action_evs[ai] = eval_child(nodes, root_children[ai]);
        }
    }

    Some(ExactSolveResult {
        root_strategy,
        root_legal,
        root_legal_len,
        root_action_evs,
    })
}
