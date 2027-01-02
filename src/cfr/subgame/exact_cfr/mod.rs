/*!
 * Shared Vectorized CFR+ Sweep Engine, Node Traits, and Driver Primitives
 * for Exact Deterministic River, Turn, and Flop Solvers.
 */

mod eval;

pub(super) use eval::*;

use super::exact_common::{ExactSolveResult, normalize_avg_dense, regret_match_dense};
use crate::game::config::{CALL_CHECK, HOLDEM_NUM_ACTIONS};

/** Fixed upper bound on per-side range clusters (`River <= 31`, `Turn/Flop <= 26`, aligned to 8 lanes). */
pub(super) const MAX_EXACT_BUCKETS: usize = 32;
const MIN_GADGET_FOLLOW: f64 = 0.70;

/** Contiguous dense arena holding decision regrets, predictive regrets, strategy sums, RNR fixed policies, and chance branches. */
pub(super) struct ExactTreeArena {
    pub regrets: Vec<f64>,
    pub pred_regrets: Vec<f64>,
    pub strat_sums: Vec<f64>,
    pub opp_fixed_strats: Vec<f64>,
    pub chance_branches: Vec<(usize, f64)>,
}

impl ExactTreeArena {
    pub(super) fn with_capacity(
        regret_floats: usize,
        fixed_strat_floats: usize,
        chance_count: usize,
    ) -> Self {
        Self {
            regrets: Vec::with_capacity(regret_floats),
            pred_regrets: Vec::with_capacity(regret_floats),
            strat_sums: Vec::with_capacity(regret_floats),
            opp_fixed_strats: Vec::with_capacity(fixed_strat_floats),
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
    pub(super) cur_opp_fix_reach: [f64; MAX_EXACT_BUCKETS],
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
            cur_opp_fix_reach: [0.0; MAX_EXACT_BUCKETS],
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
    pub rnr_p: f64,
    pub strat_w: f64,
    pub icm_bf: f64,
}

/** Scales negative payoffs for Hero by the ICM Bubble Factor while keeping opponent chip-EV. */
#[inline(always)]
pub(in crate::cfr::subgame) fn apply_icm_payoff(payoff: f64, is_hero: bool, icm_bf: f64) -> f64 {
    if is_hero && icm_bf > 1.0 + 1e-9 && payoff < 0.0 {
        payoff * icm_bf
    } else {
        payoff
    }
}

/** Compact copy-by-value decision-node descriptor referencing dense storage inside `ExactTreeArena`. */
#[derive(Clone, Copy)]
pub(super) struct ExactDecisionData {
    pub player: usize,
    pub legal: [u8; HOLDEM_NUM_ACTIONS],
    pub legal_len: usize,
    pub children: [usize; HOLDEM_NUM_ACTIONS],
    pub data_offset: usize,
    pub fix_offset: usize,
}

impl ExactDecisionData {
    #[inline]
    pub(super) fn new(
        player: usize,
        _facing_bet: bool,
        legal: [u8; HOLDEM_NUM_ACTIONS],
        legal_len: usize,
        children: [usize; HOLDEM_NUM_ACTIONS],
        tables: (usize, usize),
    ) -> Self {
        Self {
            player,
            legal,
            legal_len,
            children,
            data_offset: tables.0,
            fix_offset: tables.1,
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
    pub rnr_p: f64,
    pub use_safe_gadget: bool,
    pub num_iters: usize,
    pub compute_root_evs: bool,
    pub initial_opp_alt_ev: Option<&'a [f64]>,
    pub opp_ev_bounds: (f64, f64),
    pub icm_bf: f64,
    pub deadline: Option<std::time::Instant>,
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
    cfg: ExactSweepCfg,
    payoff: f64,
) {
    let eff_payoff = apply_icm_payoff(payoff, cfg.is_hero_sweep, cfg.icm_bf);
    if cfg.is_hero_sweep {
        let mut opp_f32 = [0.0f32; MAX_EXACT_BUCKETS];
        if cfg.rnr_p > 1e-6 {
            for o in 0..o_len {
                opp_f32[o] = (frame.cur_opp_reach[o] + frame.cur_opp_fix_reach[o]) as f32;
            }
        } else {
            for o in 0..o_len {
                opp_f32[o] = frame.cur_opp_reach[o] as f32;
            }
        }
        for (h, slot) in frame.ret_ev.iter_mut().enumerate().take(h_len) {
            let row = &compat_mat[h * o_len..(h + 1) * o_len];
            let mut compat_mass = 0.0f32;
            for o in 0..o_len {
                compat_mass += opp_f32[o] * row[o];
            }
            *slot = (compat_mass as f64) * eff_payoff;
        }
    } else {
        let hero_r = &frame.cur_hero_reach[..h_len];
        let mut ret_f32 = [0.0f32; MAX_EXACT_BUCKETS];
        for (h, &hw) in hero_r.iter().enumerate() {
            if hw == 0.0 {
                continue;
            }
            let scale = (hw * eff_payoff) as f32;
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
    let (win_pay, raw_lose_pay) = if cfg.player == 0 {
        (p1_c, -p0_c)
    } else {
        (p0_c, -p1_c)
    };
    let lose_pay = apply_icm_payoff(raw_lose_pay, cfg.is_hero_sweep, cfg.icm_bf);
    if cfg.is_hero_sweep {
        let mut opp_f32 = [0.0f32; MAX_EXACT_BUCKETS];
        if cfg.rnr_p > 1e-6 {
            for o in 0..o_len {
                opp_f32[o] = (frame.cur_opp_reach[o] + frame.cur_opp_fix_reach[o]) as f32;
            }
        } else {
            for o in 0..o_len {
                opp_f32[o] = frame.cur_opp_reach[o] as f32;
            }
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
    counts: (usize, usize),
    cfg: ExactSweepCfg,
    frame: &mut DepthFrame,
) {
    let legal_len = data.legal_len;
    let (h_len, o_len) = counts;
    let is_hero_node = (data.player == cfg.player) == cfg.is_hero_sweep;
    let count = if is_hero_node { h_len } else { o_len };
    let is_opp_update = data.player != cfg.player;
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
        regret_match_dense(
            &arena.pred_regrets[base..base + legal_len],
            &mut frame.node_strats[i],
        );
    }
}

#[inline]
pub(super) fn traverse_exact_decision<N: ExactDecisionNode>(
    nodes: &mut [N],
    arena: &mut ExactTreeArena,
    ws: &mut SolverWorkspace,
    step: ExactStep,
    _opp_bases: &[u8],
    mut visit_child: impl FnMut(&mut [N], &mut ExactTreeArena, &mut SolverWorkspace, usize, usize),
) {
    let Some(data) = nodes[step.node_idx].decision().copied() else {
        return;
    };
    populate_decision_strats(
        &data,
        arena,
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
    let use_rnr = step.cfg.is_hero_sweep && step.cfg.rnr_p > 1e-6;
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
                    if use_rnr {
                        next.cur_opp_fix_reach[..step.o_len]
                            .copy_from_slice(&cur.cur_opp_fix_reach[..step.o_len]);
                    }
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
        let has_fix = use_rnr && data.fix_offset != usize::MAX;
        for (k, &a) in data.legal.iter().enumerate().take(legal_len) {
            let act = a as usize;
            let mut branch_mass = 0.0f64;
            {
                let (cur_slice, next_slice) = ws.frames.split_at_mut(step.depth + 1);
                let cur = &cur_slice[step.depth];
                let next = &mut next_slice[0];
                if step.cfg.is_hero_sweep {
                    for o in 0..step.o_len {
                        let w_free = cur.cur_opp_reach[o] * cur.node_strats[o][k];
                        next.cur_opp_reach[o] = w_free;
                        branch_mass += w_free;
                    }
                    if has_fix {
                        for o in 0..step.o_len {
                            let fix_p = arena.opp_fixed_strats[data.fix_offset + o * legal_len + k];
                            let w_fix = cur.cur_opp_fix_reach[o] * fix_p;
                            next.cur_opp_fix_reach[o] = w_fix;
                            branch_mass += w_fix;
                        }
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
            let cur = &cur_slice[depth];
            let next = &mut next_slice[0];
            next.cur_hero_reach[..h_len].copy_from_slice(&cur.cur_hero_reach[..h_len]);
            next.cur_opp_reach[..o_len].copy_from_slice(&cur.cur_opp_reach[..o_len]);
            next.cur_opp_fix_reach[..o_len].copy_from_slice(&cur.cur_opp_fix_reach[..o_len]);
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
    let use_rnr = cfg.rnr_p > 1e-6;
    let gadget_active = cfg.use_safe_gadget && !use_rnr && o_len > 1 && burn_in > 0;
    let mut gadget_ready = false;
    let mut opp_alt_ev = [0.0f64; MAX_EXACT_BUCKETS];
    let mut gadget_regret = [[0.0f64; 2]; MAX_EXACT_BUCKETS];
    let mut gadget_pred = [[1.0f64, 0.0f64]; MAX_EXACT_BUCKETS];
    let mut eff_opp_reach = [0.0f64; MAX_EXACT_BUCKETS];
    eff_opp_reach[..o_len].copy_from_slice(cfg.opp_reach_init);

    let check_early = cfg.num_iters >= 64;
    let check_start = (cfg.num_iters / 2).max(burn_in + 20);
    let min_deadline_iters = (burn_in + 16).min(cfg.num_iters);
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
        if use_rnr {
            let free_w = 1.0 - cfg.rnr_p;
            for o in 0..o_len {
                ws.frames[0].cur_opp_reach[o] = free_w * eff_opp_reach[o];
                ws.frames[0].cur_opp_fix_reach[o] = cfg.rnr_p * eff_opp_reach[o];
            }
        } else {
            ws.frames[0].cur_opp_reach[..o_len].copy_from_slice(&eff_opp_reach[..o_len]);
            ws.frames[0].cur_opp_fix_reach[..o_len].fill(0.0);
        }
        traverse_root(
            nodes,
            arena,
            &mut ws,
            ExactSweepCfg {
                player: cfg.my_player,
                is_hero_sweep: true,
                rnr_p: cfg.rnr_p,
                strat_w,
                icm_bf: cfg.icm_bf,
            },
        );

        ws.frames[0].cur_hero_reach[..h_len].copy_from_slice(cfg.hero_reach_init);
        ws.frames[0].cur_opp_reach[..o_len].copy_from_slice(&eff_opp_reach[..o_len]);
        ws.frames[0].cur_opp_fix_reach[..o_len].fill(0.0);
        traverse_root(
            nodes,
            arena,
            &mut ws,
            ExactSweepCfg {
                player: opp_player,
                is_hero_sweep: false,
                rnr_p: 0.0,
                strat_w,
                icm_bf: 1.0,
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
        if done >= min_deadline_iters
            && (done & 3) == 0
            && cfg
                .deadline
                .is_some_and(|dl| std::time::Instant::now() >= dl)
        {
            break;
        }
        if check_early
            && done >= check_start
            && (done & 7) == 0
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
            if prev_root.iter().any(|&v| v > 0.0) && max_diff < 1.5e-3 {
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
