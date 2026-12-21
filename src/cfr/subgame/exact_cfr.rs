/*!
 * Shared Vectorized CFR+ Sweep Engine, Node Traits, and Driver Primitives
 * for Exact Deterministic River, Turn, and Flop Solvers.
 */

use super::exact_common::{ExactSolveResult, normalize_avg_dense, regret_match_dense};
use super::traversal::apply_opponent_node_lock_weights;
use crate::game::config::{CALL_CHECK, HOLDEM_NUM_ACTIONS};

/** Fixed upper bound on per-side range clusters (`River <= 31`, `Turn/Flop <= 17`, aligned to 8 lanes). */
pub(super) const MAX_EXACT_BUCKETS: usize = 32;
const MIN_GADGET_FOLLOW: f64 = 0.70;

/** Contiguous dense arena holding decision regrets, predictive regrets, strategy sums, locks, and chance branches. */
pub(super) struct ExactTreeArena {
    pub regrets: Vec<f64>,
    pub pred_regrets: Vec<f64>,
    pub strat_sums: Vec<f64>,
    pub opp_locks: Vec<(f64, f64)>,
    pub chance_branches: Vec<(usize, f64)>,
}

impl ExactTreeArena {
    pub(super) fn with_capacity(
        regret_floats: usize,
        lock_count: usize,
        chance_count: usize,
    ) -> Self {
        Self {
            regrets: Vec::with_capacity(regret_floats),
            pred_regrets: Vec::with_capacity(regret_floats),
            strat_sums: Vec::with_capacity(regret_floats),
            opp_locks: Vec::with_capacity(lock_count),
            chance_branches: Vec::with_capacity(chance_count),
        }
    }

    #[inline]
    pub(super) fn push_chance_branches(&mut self, branches: &[(usize, f64)]) -> (usize, usize) {
        let offset = self.chance_branches.len();
        self.chance_branches.extend_from_slice(branches);
        (offset, branches.len())
    }
}

/** Inline fixed-size scratch buffers reused across CFR+ iterations with zero per-node heap allocations. */
pub(super) struct DepthFrame {
    pub(super) cur_hero_reach: [f64; MAX_EXACT_BUCKETS],
    pub(super) cur_opp_reach: [f64; MAX_EXACT_BUCKETS],
    pub(super) ret_ev: [f64; MAX_EXACT_BUCKETS],
    pub(super) child_evs: [[f64; MAX_EXACT_BUCKETS]; HOLDEM_NUM_ACTIONS],
    pub(super) node_strats: [[f64; HOLDEM_NUM_ACTIONS]; MAX_EXACT_BUCKETS],
}

impl DepthFrame {
    #[inline]
    fn zeroed() -> Self {
        Self {
            cur_hero_reach: [0.0; MAX_EXACT_BUCKETS],
            cur_opp_reach: [0.0; MAX_EXACT_BUCKETS],
            ret_ev: [0.0; MAX_EXACT_BUCKETS],
            child_evs: [[0.0; MAX_EXACT_BUCKETS]; HOLDEM_NUM_ACTIONS],
            node_strats: [[0.0; HOLDEM_NUM_ACTIONS]; MAX_EXACT_BUCKETS],
        }
    }
}

/** Preallocated workspace indexed by tree depth across exact CFR+ traversals. */
pub(super) struct SolverWorkspace {
    pub(super) frames: Vec<DepthFrame>,
}

impl SolverWorkspace {
    pub(super) fn new() -> Self {
        let frames = (0..12).map(|_| DepthFrame::zeroed()).collect();
        Self { frames }
    }

    pub(super) fn ensure_depth(&mut self, depth: usize) {
        while self.frames.len() <= depth {
            self.frames.push(DepthFrame::zeroed());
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

/** Compact copy-by-value decision-node descriptor referencing dense storage inside `ExactTreeArena`. */
#[derive(Clone, Copy)]
pub(super) struct ExactDecisionData {
    pub player: usize,
    pub facing_bet: bool,
    pub legal: [u8; HOLDEM_NUM_ACTIONS],
    pub legal_len: usize,
    pub children: [usize; HOLDEM_NUM_ACTIONS],
    pub data_offset: usize,
    pub lock_offset: usize,
}

impl ExactDecisionData {
    #[inline]
    pub(super) fn new(
        player: usize,
        facing_bet: bool,
        legal: [u8; HOLDEM_NUM_ACTIONS],
        legal_len: usize,
        children: [usize; HOLDEM_NUM_ACTIONS],
        tables: (usize, usize),
    ) -> Self {
        Self {
            player,
            facing_bet,
            legal,
            legal_len,
            children,
            data_offset: tables.0,
            lock_offset: tables.1,
        }
    }
}

/** Node accessor trait enabling shared static-dispatch decision traversal and root extraction. */
pub(super) trait ExactDecisionNode {
    fn decision(&self) -> Option<&ExactDecisionData>;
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

/** Driver settings for running deterministic PCFR+ sweeps and optional root EV evaluation. */
pub(super) struct ExactDriverCfg<'a> {
    pub hero_reach_init: &'a [f64],
    pub opp_reach_init: &'a [f64],
    pub my_player: usize,
    pub has_opp_lock: bool,
    pub use_safe_gadget: bool,
    pub num_iters: usize,
    pub compute_root_evs: bool,
    pub initial_opp_alt_ev: Option<&'a [f64]>,
    pub opp_ev_bounds: (f64, f64),
}

#[inline]
pub(super) fn cfr_plus_decision_update(
    frame: &mut DepthFrame,
    arena: &mut ExactTreeArena,
    data: &ExactDecisionData,
    reach_is_hero: bool,
    active_len: usize,
    cfg: ExactSweepCfg,
) {
    let legal_len = data.legal_len;
    let reach_slice = if reach_is_hero {
        &frame.cur_hero_reach[..active_len]
    } else {
        &frame.cur_opp_reach[..active_len]
    };
    for (i, &r_w) in reach_slice.iter().enumerate() {
        let st = &frame.node_strats[i][..legal_len];
        let mut node_ev = 0.0f64;
        for (k, &p) in st.iter().enumerate() {
            node_ev += p * frame.child_evs[k][i];
        }
        frame.ret_ev[i] = node_ev;

        let base = data.data_offset + i * legal_len;
        let r_row = &mut arena.regrets[base..base + legal_len];
        let p_row = &mut arena.pred_regrets[base..base + legal_len];
        for k in 0..legal_len {
            let inst_r = frame.child_evs[k][i] - node_ev;
            let next_r = (r_row[k] + inst_r).max(0.0);
            r_row[k] = next_r;
            p_row[k] = (next_r + inst_r).max(0.0);
        }

        if cfg.strat_w > 0.0 && r_w > 0.0 {
            let weight = cfg.strat_w * r_w;
            let s_row = &mut arena.strat_sums[base..base + legal_len];
            for (s_slot, &p) in s_row.iter_mut().zip(st.iter()) {
                *s_slot += weight * p;
            }
        }
    }
}

#[inline]
pub(super) fn fill_fold_ev_compat(
    frame: &mut DepthFrame,
    compat_mat: &[f32],
    h_len: usize,
    o_len: usize,
    is_hero_sweep: bool,
    payoff: f64,
) {
    if is_hero_sweep {
        let mut opp_f32 = [0.0f32; MAX_EXACT_BUCKETS];
        for o in 0..o_len {
            opp_f32[o] = frame.cur_opp_reach[o] as f32;
        }
        for (h, slot) in frame.ret_ev.iter_mut().enumerate().take(h_len) {
            let row = &compat_mat[h * o_len..(h + 1) * o_len];
            let mut compat_mass = 0.0f32;
            for o in 0..o_len {
                compat_mass += opp_f32[o] * row[o];
            }
            *slot = (compat_mass as f64) * payoff;
        }
    } else {
        let hero_r = &frame.cur_hero_reach[..h_len];
        let mut ret_f32 = [0.0f32; MAX_EXACT_BUCKETS];
        for (h, &hw) in hero_r.iter().enumerate() {
            if hw == 0.0 {
                continue;
            }
            let scale = (hw * payoff) as f32;
            let row = &compat_mat[h * o_len..(h + 1) * o_len];
            for o in 0..o_len {
                ret_f32[o] += scale * row[o];
            }
        }
        let ret_out = &mut frame.ret_ev[..o_len];
        for o in 0..o_len {
            ret_out[o] = ret_f32[o] as f64;
        }
    }
}

#[inline]
pub(super) fn fill_showdown_ev(
    frame: &mut DepthFrame,
    win_mat: &[f32],
    lose_mat: &[f32],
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
        let mut opp_f32 = [0.0f32; MAX_EXACT_BUCKETS];
        for o in 0..o_len {
            opp_f32[o] = frame.cur_opp_reach[o] as f32;
        }
        for (h, slot) in frame.ret_ev.iter_mut().enumerate().take(h_len) {
            let row = h * o_len;
            let wrow = &win_mat[row..row + o_len];
            let lrow = &lose_mat[row..row + o_len];
            let mut acc_w = 0.0f32;
            let mut acc_l = 0.0f32;
            for o in 0..o_len {
                let ow = opp_f32[o];
                acc_w += ow * wrow[o];
                acc_l += ow * lrow[o];
            }
            *slot = (acc_w as f64) * win_pay + (acc_l as f64) * lose_pay;
        }
    } else {
        let hero_r = &frame.cur_hero_reach[..h_len];
        let mut ret_f32 = [0.0f32; MAX_EXACT_BUCKETS];
        for (h, &hw) in hero_r.iter().enumerate() {
            if hw == 0.0 {
                continue;
            }
            let hw_win = (hw * win_pay) as f32;
            let hw_lose = (hw * lose_pay) as f32;
            let row = h * o_len;
            let wrow = &win_mat[row..row + o_len];
            let lrow = &lose_mat[row..row + o_len];
            for o in 0..o_len {
                ret_f32[o] += hw_win * lrow[o] + hw_lose * wrow[o];
            }
        }
        let ret_out = &mut frame.ret_ev[..o_len];
        for o in 0..o_len {
            ret_out[o] = ret_f32[o] as f64;
        }
    }
}

#[inline]
fn populate_decision_strats(
    data: &ExactDecisionData,
    arena: &ExactTreeArena,
    opp_bases: &[u8],
    counts: (usize, usize),
    cfg: ExactSweepCfg,
    frame: &mut DepthFrame,
) {
    let legal_len = data.legal_len;
    let act_slice = &data.legal[..legal_len];
    let (h_len, o_len) = counts;
    let is_hero_node = (data.player == cfg.player) == cfg.is_hero_sweep;
    let count = if is_hero_node { h_len } else { o_len };
    let is_opp_update = data.player != cfg.player;
    let is_opp_node = (data.player != cfg.player) == cfg.is_hero_sweep;
    let apply_lock =
        cfg.is_hero_sweep && is_opp_node && cfg.has_opp_lock && data.lock_offset != usize::MAX;
    let reach_slice = if is_hero_node {
        &frame.cur_hero_reach[..count]
    } else {
        &frame.cur_opp_reach[..count]
    };

    for (i, &r_w) in reach_slice.iter().enumerate() {
        if is_opp_update && r_w == 0.0 {
            continue;
        }
        let base = data.data_offset + i * legal_len;
        let dense = &mut frame.node_strats[i];
        regret_match_dense(&arena.pred_regrets[base..base + legal_len], dense);
        if apply_lock {
            let mut sparse = [0.0f64; HOLDEM_NUM_ACTIONS];
            for (k, &a) in act_slice.iter().enumerate() {
                sparse[a as usize] = dense[k];
            }
            let (fold_m, raise_m) = arena.opp_locks[data.lock_offset + i];
            apply_opponent_node_lock_weights(
                &mut sparse,
                data.facing_bet,
                Some(opp_bases[i] as usize),
                fold_m,
                raise_m,
                act_slice,
            );
            for (k, &a) in act_slice.iter().enumerate() {
                dense[k] = sparse[a as usize];
            }
        }
    }
}

#[inline]
pub(super) fn traverse_exact_decision<N: ExactDecisionNode>(
    nodes: &mut [N],
    arena: &mut ExactTreeArena,
    ws: &mut SolverWorkspace,
    step: ExactStep,
    opp_bases: &[u8],
    mut visit_child: impl FnMut(&mut [N], &mut ExactTreeArena, &mut SolverWorkspace, usize, usize),
) {
    let Some(data) = nodes[step.node_idx].decision().copied() else {
        return;
    };
    populate_decision_strats(
        &data,
        arena,
        opp_bases,
        (step.h_len, step.o_len),
        step.cfg,
        &mut ws.frames[step.depth],
    );

    let legal_len = data.legal_len;
    let active_len = if step.cfg.is_hero_sweep {
        step.h_len
    } else {
        step.o_len
    };
    if data.player == step.cfg.player {
        for (k, &a) in data.legal.iter().enumerate().take(legal_len) {
            let act = a as usize;
            {
                let (cur_slice, next_slice) = ws.frames.split_at_mut(step.depth + 1);
                let cur = &cur_slice[step.depth];
                let next = &mut next_slice[0];
                if step.cfg.is_hero_sweep {
                    for h in 0..step.h_len {
                        next.cur_hero_reach[h] = cur.cur_hero_reach[h] * cur.node_strats[h][k];
                    }
                    next.cur_opp_reach[..step.o_len]
                        .copy_from_slice(&cur.cur_opp_reach[..step.o_len]);
                } else {
                    for o in 0..step.o_len {
                        next.cur_opp_reach[o] = cur.cur_opp_reach[o] * cur.node_strats[o][k];
                    }
                    next.cur_hero_reach[..step.h_len]
                        .copy_from_slice(&cur.cur_hero_reach[..step.h_len]);
                }
            }
            visit_child(nodes, arena, ws, step.depth + 1, data.children[act]);
            let (cur_slice, next_slice) = ws.frames.split_at_mut(step.depth + 1);
            cur_slice[step.depth].child_evs[k][..active_len]
                .copy_from_slice(&next_slice[0].ret_ev[..active_len]);
        }

        cfr_plus_decision_update(
            &mut ws.frames[step.depth],
            arena,
            &data,
            step.cfg.is_hero_sweep,
            active_len,
            step.cfg,
        );
    } else {
        ws.frames[step.depth].ret_ev[..active_len].fill(0.0);
        for (k, &a) in data.legal.iter().enumerate().take(legal_len) {
            let act = a as usize;
            let mut branch_mass = 0.0f64;
            {
                let (cur_slice, next_slice) = ws.frames.split_at_mut(step.depth + 1);
                let cur = &cur_slice[step.depth];
                let next = &mut next_slice[0];
                if step.cfg.is_hero_sweep {
                    for o in 0..step.o_len {
                        let w = cur.cur_opp_reach[o] * cur.node_strats[o][k];
                        next.cur_opp_reach[o] = w;
                        branch_mass += w;
                    }
                    if branch_mass > 1e-15 {
                        next.cur_hero_reach[..step.h_len]
                            .copy_from_slice(&cur.cur_hero_reach[..step.h_len]);
                    }
                } else {
                    for h in 0..step.h_len {
                        let w = cur.cur_hero_reach[h] * cur.node_strats[h][k];
                        next.cur_hero_reach[h] = w;
                        branch_mass += w;
                    }
                    if branch_mass > 1e-15 {
                        next.cur_opp_reach[..step.o_len]
                            .copy_from_slice(&cur.cur_opp_reach[..step.o_len]);
                    }
                }
            }
            if branch_mass > 1e-15 {
                visit_child(nodes, arena, ws, step.depth + 1, data.children[act]);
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
    arena: &mut ExactTreeArena,
    ws: &mut SolverWorkspace,
    depth: usize,
    counts: (usize, usize),
    branches: &[(usize, f64)],
    mut visit_child: impl FnMut(&mut [N], &mut ExactTreeArena, &mut SolverWorkspace, usize, usize),
) {
    let (h_len, o_len) = counts;
    let active_len = h_len.max(o_len);
    ws.frames[depth].ret_ev[..active_len].fill(0.0);
    for &(child_idx, prob) in branches {
        {
            let (cur_slice, next_slice) = ws.frames.split_at_mut(depth + 1);
            next_slice[0].cur_hero_reach[..h_len]
                .copy_from_slice(&cur_slice[depth].cur_hero_reach[..h_len]);
            next_slice[0].cur_opp_reach[..o_len]
                .copy_from_slice(&cur_slice[depth].cur_opp_reach[..o_len]);
        }
        visit_child(nodes, arena, ws, depth + 1, child_idx);
        let (cur_slice, next_slice) = ws.frames.split_at_mut(depth + 1);
        let cur = &mut cur_slice[depth];
        let next = &next_slice[0];
        for i in 0..active_len {
            cur.ret_ev[i] += prob * next.ret_ev[i];
        }
    }
}

#[inline]
pub(super) fn eval_fold_avg(opp_reach: &[f64], compat_mat: &[f32], payoff: f64) -> f64 {
    let mut compat_mass = 0.0f64;
    for (o, &w) in opp_reach.iter().enumerate() {
        compat_mass += w * (compat_mat[o] as f64);
    }
    compat_mass * payoff
}

#[inline]
pub(super) fn eval_showdown_avg(
    opp_reach: &[f64],
    win_mat: &[f32],
    lose_mat: &[f32],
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
        ev += w * ((win_mat[o] as f64) * win_pay + (lose_mat[o] as f64) * lose_pay);
    }
    ev
}

pub(super) fn eval_exact_decision_avg(
    data: &ExactDecisionData,
    arena: &ExactTreeArena,
    opp_bases: &[u8],
    opp_reach: &[f64],
    my_player: usize,
    has_opp_lock: bool,
    mut eval_child: impl FnMut(usize, &[f64]) -> f64,
) -> f64 {
    let o_len = opp_reach.len();
    let legal_len = data.legal_len;
    let act_slice = &data.legal[..legal_len];
    if data.player == my_player {
        let base = data.data_offset;
        let st = normalize_avg_dense(
            &arena.strat_sums[base..base + legal_len],
            &arena.regrets[base..base + legal_len],
            act_slice,
        );
        let mut ev = 0.0f64;
        for &a in act_slice {
            let ai = a as usize;
            if st[ai] > 1e-12 {
                ev += st[ai] * eval_child(data.children[ai], opp_reach);
            }
        }
        ev
    } else {
        let mut next_opp = [0.0f64; MAX_EXACT_BUCKETS];
        let mut opp_strats = [[0.0f64; HOLDEM_NUM_ACTIONS]; MAX_EXACT_BUCKETS];
        let apply_lock = has_opp_lock && data.lock_offset != usize::MAX;
        for o in 0..o_len {
            let base = data.data_offset + o * legal_len;
            let mut st = normalize_avg_dense(
                &arena.strat_sums[base..base + legal_len],
                &arena.regrets[base..base + legal_len],
                act_slice,
            );
            if apply_lock {
                let (fold_m, raise_m) = arena.opp_locks[data.lock_offset + o];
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
                total_ev += eval_child(data.children[ai], &next_opp[..o_len]);
            }
        }
        total_ev
    }
}

#[inline]
pub(super) fn eval_fold_opp_cfv(
    hero_reach: &[f64],
    compat_mat: &[f32],
    o_len: usize,
    opp_payoff: f64,
    out: &mut [f64; MAX_EXACT_BUCKETS],
) {
    out[..o_len].fill(0.0);
    for (h, &hw) in hero_reach.iter().enumerate() {
        if hw == 0.0 {
            continue;
        }
        let scale = hw * opp_payoff;
        let row = &compat_mat[h * o_len..(h + 1) * o_len];
        for o in 0..o_len {
            out[o] += scale * (row[o] as f64);
        }
    }
}

#[inline]
pub(super) fn eval_showdown_opp_cfv(
    hero_reach: &[f64],
    win_mat: &[f32],
    lose_mat: &[f32],
    o_len: usize,
    contribs: (f64, f64),
    opp_player: usize,
    out: &mut [f64; MAX_EXACT_BUCKETS],
) {
    let (p0_contrib, p1_contrib) = contribs;
    out[..o_len].fill(0.0);
    for (h, &hw) in hero_reach.iter().enumerate() {
        if hw == 0.0 {
            continue;
        }
        let row = h * o_len;
        if opp_player == 0 {
            for o in 0..o_len {
                out[o] += hw
                    * ((win_mat[row + o] as f64) * p1_contrib
                        - (lose_mat[row + o] as f64) * p0_contrib);
            }
        } else {
            for o in 0..o_len {
                out[o] += hw
                    * ((lose_mat[row + o] as f64) * p0_contrib
                        - (win_mat[row + o] as f64) * p1_contrib);
            }
        }
    }
}

#[inline]
pub(super) fn eval_turn_leaf_opp_cfv(
    hero_reach: &[f64],
    payoff_p0_mat: &[f32],
    o_len: usize,
    opp_player: usize,
    out: &mut [f64; MAX_EXACT_BUCKETS],
) {
    let sign = if opp_player == 0 { 1.0 } else { -1.0 };
    out[..o_len].fill(0.0);
    for (h, &hw) in hero_reach.iter().enumerate() {
        if hw == 0.0 {
            continue;
        }
        let scale = sign * hw;
        let row = &payoff_p0_mat[h * o_len..(h + 1) * o_len];
        for o in 0..o_len {
            out[o] += scale * (row[o] as f64);
        }
    }
}

/** Read-only context for evaluating opponent counterfactual values under solved average strategies. */
pub(super) struct OppCfvEvalCtx<'a> {
    pub arena: &'a ExactTreeArena,
    pub opp_bases: &'a [u8],
    pub o_len: usize,
    pub my_player: usize,
    pub has_opp_lock: bool,
}

/** Read-only evaluation of opponent counterfactual values `[0..o_len]` under solved average strategies. */
pub(super) fn eval_decision_opp_cfv_avg(
    data: &ExactDecisionData,
    ctx: &OppCfvEvalCtx<'_>,
    hero_reach: &[f64],
    out: &mut [f64; MAX_EXACT_BUCKETS],
    mut eval_child: impl FnMut(usize, &[f64], &mut [f64; MAX_EXACT_BUCKETS]),
) {
    let o_len = ctx.o_len;
    out[..o_len].fill(0.0);
    let legal_len = data.legal_len;
    let act_slice = &data.legal[..legal_len];
    let mut child_ev = [0.0f64; MAX_EXACT_BUCKETS];

    if data.player == ctx.my_player {
        let h_len = hero_reach.len();
        let mut hero_strats = [[0.0f64; HOLDEM_NUM_ACTIONS]; MAX_EXACT_BUCKETS];
        for (h, slot) in hero_strats.iter_mut().enumerate().take(h_len) {
            let base = data.data_offset + h * legal_len;
            *slot = normalize_avg_dense(
                &ctx.arena.strat_sums[base..base + legal_len],
                &ctx.arena.regrets[base..base + legal_len],
                act_slice,
            );
        }
        let mut next_hero = [0.0f64; MAX_EXACT_BUCKETS];
        for &a in act_slice {
            let ai = a as usize;
            let mut sum_h = 0.0f64;
            for h in 0..h_len {
                let w = hero_reach[h] * hero_strats[h][ai];
                next_hero[h] = w;
                sum_h += w;
            }
            if sum_h > 1e-15 {
                eval_child(data.children[ai], &next_hero[..h_len], &mut child_ev);
                for o in 0..o_len {
                    out[o] += child_ev[o];
                }
            }
        }
    } else {
        let apply_lock = ctx.has_opp_lock && data.lock_offset != usize::MAX;
        let mut opp_strats = [[0.0f64; HOLDEM_NUM_ACTIONS]; MAX_EXACT_BUCKETS];
        for (o, slot) in opp_strats.iter_mut().enumerate().take(o_len) {
            let base = data.data_offset + o * legal_len;
            let mut st = normalize_avg_dense(
                &ctx.arena.strat_sums[base..base + legal_len],
                &ctx.arena.regrets[base..base + legal_len],
                act_slice,
            );
            if apply_lock {
                let (fold_m, raise_m) = ctx.arena.opp_locks[data.lock_offset + o];
                apply_opponent_node_lock_weights(
                    &mut st,
                    data.facing_bet,
                    Some(ctx.opp_bases[o] as usize),
                    fold_m,
                    raise_m,
                    act_slice,
                );
            }
            *slot = st;
        }
        for &a in act_slice {
            let ai = a as usize;
            eval_child(data.children[ai], hero_reach, &mut child_ev);
            for o in 0..o_len {
                out[o] += opp_strats[o][ai] * child_ev[o];
            }
        }
    }
}

/**
 * Exact pairwise P0 expected payoff matrix `V*(h, o)` under solved average strategies
 * at a decision node (used for self-supervised `LeafValueNet` ground-truth extraction).
 */
pub(super) fn eval_decision_pairwise_p0_ev_mat(
    data: &ExactDecisionData,
    arena: &ExactTreeArena,
    h_len: usize,
    o_len: usize,
    my_player: usize,
    out: &mut [f64],
    mut eval_child: impl FnMut(usize, &mut [f64]),
) {
    let mat_len = h_len * o_len;
    out[..mat_len].fill(0.0);
    let legal_len = data.legal_len;
    let act_slice = &data.legal[..legal_len];
    let acting_is_hero = data.player == my_player;
    let actor_count = if acting_is_hero { h_len } else { o_len };
    let mut strats = [[0.0f64; HOLDEM_NUM_ACTIONS]; MAX_EXACT_BUCKETS];
    for (idx, slot) in strats.iter_mut().enumerate().take(actor_count) {
        let base = data.data_offset + idx * legal_len;
        *slot = normalize_avg_dense(
            &arena.strat_sums[base..base + legal_len],
            &arena.regrets[base..base + legal_len],
            act_slice,
        );
    }
    let mut child_mat = vec![0.0f64; mat_len];
    for &a in act_slice {
        let ai = a as usize;
        eval_child(data.children[ai], &mut child_mat);
        if acting_is_hero {
            for (h, st_row) in strats.iter().enumerate().take(h_len) {
                let p = st_row[ai];
                if p <= 0.0 {
                    continue;
                }
                let row = h * o_len;
                for o in 0..o_len {
                    out[row + o] += p * child_mat[row + o];
                }
            }
        } else {
            for h in 0..h_len {
                let row = h * o_len;
                for (o, st_row) in strats.iter().enumerate().take(o_len) {
                    out[row + o] += st_row[ai] * child_mat[row + o];
                }
            }
        }
    }
}

pub(super) fn run_exact_cfr_driver<N: ExactDecisionNode>(
    nodes: &mut [N],
    arena: &mut ExactTreeArena,
    cfg: &ExactDriverCfg<'_>,
    mut traverse_root: impl FnMut(&mut [N], &mut ExactTreeArena, &mut SolverWorkspace, ExactSweepCfg),
    mut eval_child: impl FnMut(&[N], &ExactTreeArena, usize) -> f64,
) -> Option<ExactSolveResult> {
    if nodes.is_empty() {
        return None;
    }
    let h_len = cfg.hero_reach_init.len();
    let o_len = cfg.opp_reach_init.len();
    assert!(
        h_len <= MAX_EXACT_BUCKETS && o_len <= MAX_EXACT_BUCKETS,
        "exact subgame bucket count exceeds MAX_EXACT_BUCKETS"
    );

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
                solved_posterior: None,
            });
        }
    };

    let opp_player = 1 - cfg.my_player;
    let burn_in = cfg.num_iters / 4;
    let mut ws = SolverWorkspace::new();
    let gadget_active = cfg.use_safe_gadget && !cfg.has_opp_lock && o_len > 1 && burn_in > 0;
    let mut gadget_ready = false;
    let mut opp_alt_ev = [0.0f64; MAX_EXACT_BUCKETS];
    let mut gadget_regret = [[0.0f64; 2]; MAX_EXACT_BUCKETS];
    let mut gadget_pred = [[1.0f64, 0.0f64]; MAX_EXACT_BUCKETS];
    let mut eff_opp_reach = [0.0f64; MAX_EXACT_BUCKETS];
    eff_opp_reach[..o_len].copy_from_slice(cfg.opp_reach_init);

    let check_early = cfg.num_iters >= 64;
    let check_start = ((cfg.num_iters * 2) / 3).max(burn_in + 24);
    let mut prev_root = [0.0f64; HOLDEM_NUM_ACTIONS];
    let mut stable_checks = 0u8;

    for t in 0..cfg.num_iters {
        let mut gadget_follow_p = [1.0f64; MAX_EXACT_BUCKETS];
        if gadget_active && gadget_ready {
            for o in 0..o_len {
                let p0 = gadget_pred[o][0].max(0.0);
                let p1 = gadget_pred[o][1].max(0.0);
                let p_follow = if p0 + p1 > 1e-12 { p0 / (p0 + p1) } else { 1.0 };
                gadget_follow_p[o] = p_follow;
                eff_opp_reach[o] = cfg.opp_reach_init[o]
                    * (MIN_GADGET_FOLLOW + (1.0 - MIN_GADGET_FOLLOW) * p_follow);
            }
        }

        let strat_w = if t >= burn_in {
            let k = (t - burn_in + 1) as f64;
            k * k
        } else {
            0.0
        };
        ws.frames[0].cur_hero_reach[..h_len].copy_from_slice(cfg.hero_reach_init);
        ws.frames[0].cur_opp_reach[..o_len].copy_from_slice(&eff_opp_reach[..o_len]);
        traverse_root(
            nodes,
            arena,
            &mut ws,
            ExactSweepCfg {
                player: cfg.my_player,
                is_hero_sweep: true,
                has_opp_lock: cfg.has_opp_lock,
                strat_w,
            },
        );

        ws.frames[0].cur_hero_reach[..h_len].copy_from_slice(cfg.hero_reach_init);
        ws.frames[0].cur_opp_reach[..o_len].copy_from_slice(&eff_opp_reach[..o_len]);
        traverse_root(
            nodes,
            arena,
            &mut ws,
            ExactSweepCfg {
                player: opp_player,
                is_hero_sweep: false,
                has_opp_lock: false,
                strat_w,
            },
        );

        if gadget_active {
            if !gadget_ready {
                if t + 1 == burn_in {
                    if let Some(prior_cfv) = cfg.initial_opp_alt_ev {
                        let (lo, hi) = cfg.opp_ev_bounds;
                        for o in 0..o_len {
                            let cur_v = ws.frames[0].ret_ev[o];
                            let prior_v = prior_cfv.get(o).copied().unwrap_or(f64::NAN);
                            opp_alt_ev[o] = if prior_v.is_finite() {
                                0.60 * prior_v.clamp(lo, hi) + 0.40 * cur_v
                            } else {
                                cur_v
                            };
                        }
                    } else {
                        opp_alt_ev[..o_len].copy_from_slice(&ws.frames[0].ret_ev[..o_len]);
                    }
                    gadget_ready = true;
                }
            } else {
                for o in 0..o_len {
                    let v_follow = ws.frames[0].ret_ev[o];
                    let v_term = opp_alt_ev[o];
                    let pf = gadget_follow_p[o];
                    let g_ev = pf * v_follow + (1.0 - pf) * v_term;
                    let ir0 = v_follow - g_ev;
                    let ir1 = v_term - g_ev;
                    let r0 = (gadget_regret[o][0] + ir0).max(0.0);
                    let r1 = (gadget_regret[o][1] + ir1).max(0.0);
                    gadget_regret[o] = [r0, r1];
                    gadget_pred[o] = [(r0 + ir0).max(0.0), (r1 + ir1).max(0.0)];
                }
            }
        }

        let done = t + 1;
        if check_early
            && done >= check_start
            && (done & 15) == 0
            && done < cfg.num_iters
            && let Some(root_data) = nodes[0].decision()
        {
            let off = root_data.data_offset;
            let len = root_data.legal_len;
            let cur_root = normalize_avg_dense(
                &arena.strat_sums[off..off + len],
                &arena.regrets[off..off + len],
                &root_data.legal[..len],
            );
            let mut max_diff = 0.0f64;
            for a in 0..HOLDEM_NUM_ACTIONS {
                let d = (cur_root[a] - prev_root[a]).abs();
                if d > max_diff {
                    max_diff = d;
                }
            }
            if prev_root.iter().any(|&v| v > 0.0) && max_diff < 1.0e-3 {
                stable_checks += 1;
                if stable_checks >= 2 {
                    break;
                }
            } else {
                stable_checks = 0;
            }
            prev_root = cur_root;
        }
    }

    let root_strategy = match nodes[0].decision() {
        Some(data) => normalize_avg_dense(
            &arena.strat_sums[data.data_offset..data.data_offset + data.legal_len],
            &arena.regrets[data.data_offset..data.data_offset + data.legal_len],
            &data.legal[..data.legal_len],
        ),
        None => [0.0; HOLDEM_NUM_ACTIONS],
    };

    let mut root_action_evs = [0.0f64; HOLDEM_NUM_ACTIONS];
    if cfg.compute_root_evs {
        for &a in &root_legal[..root_legal_len] {
            let ai = a as usize;
            root_action_evs[ai] = eval_child(nodes, arena, root_children[ai]);
        }
    }

    Some(ExactSolveResult {
        root_strategy,
        root_legal,
        root_legal_len,
        root_action_evs,
        solved_posterior: None,
    })
}
