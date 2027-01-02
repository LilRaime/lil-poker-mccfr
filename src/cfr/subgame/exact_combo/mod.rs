/*!
 * Shared Exact-Combo $O(N)$ PCFR+ Engine with Root-Level Zero-Sum RNR
 * (PioSOLVER / TexasSolver inclusion-exclusion showdown & fold kernels).
 */

mod kernels;

pub(in crate::cfr::subgame) use kernels::{
    eval_single_hero_fold_ev, eval_single_hero_showdown_ev, exact_combo_icm_payoff,
    fill_exact_combo_fold_ev, fill_exact_combo_showdown_ev_indexed,
    fill_exact_combo_showdown_ev_sorted, leaf_opp_reach,
};

use super::{
    exact_common::{
        ExactSolveResult, PRIOR_REGRET_WEIGHT, normalize_avg_dense, regret_match_dense,
    },
    rnr::{build_rnr_fixed_opp_strategy, compute_rnr_confidence},
    solver::OppStreetProfile,
};
use crate::{
    cfr::fallback::get_postflop_fallback_by_bucket,
    game::{
        config::{CALL_CHECK, HOLDEM_NUM_ACTIONS},
        holdem::TexasHoldemGame,
    },
};

const MIN_GADGET_FOLLOW: f64 = 0.70;

/** Compact exact two-card hand entry aligned across Hero and Opponent ranges. */
#[derive(Debug, Clone, Copy)]
pub(super) struct ExactComboEntry {
    pub c0: u8,
    pub c1: u8,
    pub combo_idx: u16,
    pub base_bucket: u8,
    pub score: u64,
}

/** Builds contiguous half-open `[start, end)` tie-group spans over a slice sorted by score. */
pub(super) fn build_tie_groups_from_scores<T>(
    items: &[T],
    mut score_of: impl FnMut(&T) -> u64,
) -> Vec<(u16, u16)> {
    let mut groups = Vec::new();
    let n = items.len();
    let mut start = 0usize;
    while start < n {
        let s = score_of(&items[start]);
        let mut end = start + 1;
        while end < n && score_of(&items[end]) == s {
            end += 1;
        }
        groups.push((start as u16, end as u16));
        start = end;
    }
    groups
}

/** Contiguous dense arena storing per-combo regrets, predictive regrets, strategy sums, RNR fixed policies, and chance branches. */
pub(super) struct ExactComboArena {
    pub regrets: Vec<f64>,
    pub pred_regrets: Vec<f64>,
    pub strat_sums: Vec<f64>,
    pub opp_fixed_strats: Vec<f64>,
    pub chance_branches: Vec<(usize, f64)>,
}

impl ExactComboArena {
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

/** Copy-by-value decision descriptor indexing dense per-combo storage in `ExactComboArena`. */
#[derive(Clone, Copy)]
pub(super) struct ExactComboDecision {
    pub player: usize,
    pub legal: [u8; HOLDEM_NUM_ACTIONS],
    pub legal_len: usize,
    pub children: [usize; HOLDEM_NUM_ACTIONS],
    pub data_offset: usize,
    pub fix_offset: usize,
}

impl ExactComboDecision {
    #[inline]
    pub(super) fn new(
        player: usize,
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

/** Node accessor trait for shared static-dispatch exact-combo decision traversal. */
pub(super) trait ExactComboDecisionNode {
    fn decision(&self) -> Option<&ExactComboDecision>;
}

/** Preallocated per-depth scratch frame sized once to `n` exact combos. */
pub(super) struct ExactComboFrame {
    pub cur_hero_reach: Vec<f64>,
    pub cur_opp_reach: Vec<f64>,
    pub cur_opp_fix_reach: Vec<f64>,
    pub opp_sum_scratch: Vec<f64>,
    pub ret_ev: Vec<f64>,
    pub child_evs: [Vec<f64>; HOLDEM_NUM_ACTIONS],
    pub node_strats: Vec<[f64; HOLDEM_NUM_ACTIONS]>,
}

impl ExactComboFrame {
    fn new(n: usize) -> Self {
        Self {
            cur_hero_reach: vec![0.0; n],
            cur_opp_reach: vec![0.0; n],
            cur_opp_fix_reach: vec![0.0; n],
            opp_sum_scratch: vec![0.0; n],
            ret_ev: vec![0.0; n],
            child_evs: std::array::from_fn(|_| vec![0.0; n]),
            node_strats: vec![[0.0; HOLDEM_NUM_ACTIONS]; n],
        }
    }
}

/** Preallocated workspace reused across all exact-combo CFR+ sweeps with zero per-sweep heap allocations. */
pub(super) struct ExactComboWorkspace {
    n: usize,
    pub frames: Vec<ExactComboFrame>,
}

impl ExactComboWorkspace {
    pub(super) fn new(n: usize, initial_depth: usize) -> Self {
        let frames = (0..initial_depth)
            .map(|_| ExactComboFrame::new(n))
            .collect();
        Self { n, frames }
    }

    #[inline]
    pub(super) fn ensure_depth(&mut self, depth: usize) {
        while self.frames.len() <= depth {
            self.frames.push(ExactComboFrame::new(self.n));
        }
    }
}

/** Per-sweep configuration passed down exact-combo CFR+ traversals. */
#[derive(Clone, Copy)]
pub(super) struct ExactComboSweepCfg {
    pub player: usize,
    pub is_hero_sweep: bool,
    pub rnr_p: f64,
    pub strat_w: f64,
    pub icm_bf: f64,
}

/** Per-step cursor for `traverse_exact_combo_decision`. */
#[derive(Clone, Copy)]
pub(super) struct ExactComboStep {
    pub depth: usize,
    pub node_idx: usize,
    pub n: usize,
    pub cfg: ExactComboSweepCfg,
}

/** Initialization parameters for one exact-combo decision node. */
pub(super) struct ExactComboNodeInitCfg<'a> {
    pub cur_p: usize,
    pub my_player: usize,
    pub is_root: bool,
    pub hero_idx: usize,
    pub legal: &'a [u8],
    pub combo_bases: &'a [u8],
    pub blueprint_root_opt: Option<&'a [f64; HOLDEM_NUM_ACTIONS]>,
    pub opp_prior_bias: Option<(f64, f64)>,
    pub opp_profile: Option<OppStreetProfile>,
}

/** Driver configuration for deterministic exact-combo PCFR+ with optional Safe Gadget or RNR. */
pub(super) struct ExactComboDriverCfg<'a> {
    pub hero_reach_init: &'a [f64],
    pub opp_reach_init: &'a [f64],
    pub hero_idx: usize,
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

/** Appends dense per-combo decision priors and optional RNR fixed opponent policies to `arena`. */
pub(super) fn push_exact_combo_decision_tables(
    arena: &mut ExactComboArena,
    game: &TexasHoldemGame,
    cfg: &ExactComboNodeInitCfg<'_>,
) -> (usize, usize) {
    let cur_p = cfg.cur_p;
    let legal = cfg.legal;
    let legal_len = legal.len();
    let n = cfg.combo_bases.len();
    let opp = 1 - cur_p;
    let to_call = (game.contributions[opp] - game.contributions[cur_p]).max(0);
    let pot = game.contributions[0] + game.contributions[1];
    let facing_bet = to_call > 0;
    let total = n * legal_len;

    let data_offset = arena.regrets.len();
    arena.regrets.reserve(total);
    arena.pred_regrets.reserve(total);
    arena.strat_sums.resize(arena.strat_sums.len() + total, 0.0);

    let mut prior_cache = [[0.0f64; HOLDEM_NUM_ACTIONS]; 112];
    let mut cached = [false; 112];
    let mut fix_cache = [[0.0f64; HOLDEM_NUM_ACTIONS]; 112];
    let mut fix_cached = [false; 112];

    let rnr_p = if cur_p != cfg.my_player {
        compute_rnr_confidence(cfg.opp_prior_bias, cfg.opp_profile)
    } else {
        0.0
    };
    let has_fix = rnr_p > 1e-6;
    let fix_offset = if has_fix {
        let off = arena.opp_fixed_strats.len();
        arena.opp_fixed_strats.reserve(total);
        off
    } else {
        usize::MAX
    };

    for (i, &b) in cfg.combo_bases.iter().enumerate() {
        let base_b = (b as usize).min(111);
        let prior = if cur_p == cfg.my_player
            && cfg.is_root
            && i == cfg.hero_idx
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
                if !cached[base_b] {
                    prior_cache[base_b] =
                        get_postflop_fallback_by_bucket(base_b, game.round, to_call, pot, legal);
                    cached[base_b] = true;
                }
                prior_cache[base_b]
            }
        } else {
            if !cached[base_b] {
                prior_cache[base_b] =
                    get_postflop_fallback_by_bucket(base_b, game.round, to_call, pot, legal);
                cached[base_b] = true;
            }
            prior_cache[base_b]
        };
        for &a in legal {
            let init_r = prior[a as usize] * PRIOR_REGRET_WEIGHT;
            arena.regrets.push(init_r);
            arena.pred_regrets.push(init_r);
        }
        if has_fix {
            if !fix_cached[base_b] {
                fix_cache[base_b] = build_rnr_fixed_opp_strategy(
                    game.round,
                    facing_bet,
                    base_b,
                    &prior,
                    legal,
                    cfg.opp_prior_bias,
                    cfg.opp_profile,
                );
                fix_cached[base_b] = true;
            }
            let fixed = &fix_cache[base_b];
            for &a in legal {
                arena.opp_fixed_strats.push(fixed[a as usize]);
            }
        }
    }
    (data_offset, fix_offset)
}

/** Shared PCFR+ exact-combo decision traversal with root-level RNR support. */
#[inline]
pub(super) fn traverse_exact_combo_decision<N: ExactComboDecisionNode>(
    nodes: &mut [N],
    arena: &mut ExactComboArena,
    ws: &mut ExactComboWorkspace,
    step: ExactComboStep,
    mut visit_child: impl FnMut(&mut [N], &mut ExactComboArena, &mut ExactComboWorkspace, usize, usize),
) {
    let Some(data) = nodes[step.node_idx].decision().copied() else {
        return;
    };
    let n = step.n;
    let legal_len = data.legal_len;
    let use_rnr = step.cfg.is_hero_sweep && step.cfg.rnr_p > 1e-6;
    let is_updating_node = data.player == step.cfg.player;
    let is_hero_node = (data.player == step.cfg.player) == step.cfg.is_hero_sweep;

    {
        let frame = &mut ws.frames[step.depth];
        let reach_slice = if is_hero_node {
            &frame.cur_hero_reach[..n]
        } else {
            &frame.cur_opp_reach[..n]
        };
        for (i, &rw) in reach_slice.iter().enumerate() {
            if !is_updating_node && rw == 0.0 {
                continue;
            }
            let base = data.data_offset + i * legal_len;
            regret_match_dense(
                &arena.pred_regrets[base..base + legal_len],
                &mut frame.node_strats[i],
            );
        }
    }

    if is_updating_node {
        for (k, &a) in data.legal.iter().enumerate().take(legal_len) {
            let act = a as usize;
            {
                let (cur_slice, next_slice) = ws.frames.split_at_mut(step.depth + 1);
                let cur = &cur_slice[step.depth];
                let next = &mut next_slice[0];
                if step.cfg.is_hero_sweep {
                    for i in 0..n {
                        next.cur_hero_reach[i] = cur.cur_hero_reach[i] * cur.node_strats[i][k];
                    }
                    next.cur_opp_reach[..n].copy_from_slice(&cur.cur_opp_reach[..n]);
                    if use_rnr {
                        next.cur_opp_fix_reach[..n].copy_from_slice(&cur.cur_opp_fix_reach[..n]);
                    }
                } else {
                    for i in 0..n {
                        next.cur_opp_reach[i] = cur.cur_opp_reach[i] * cur.node_strats[i][k];
                    }
                    next.cur_hero_reach[..n].copy_from_slice(&cur.cur_hero_reach[..n]);
                }
            }
            visit_child(nodes, arena, ws, step.depth + 1, data.children[act]);
            let (cur_slice, next_slice) = ws.frames.split_at_mut(step.depth + 1);
            cur_slice[step.depth].child_evs[k][..n].copy_from_slice(&next_slice[0].ret_ev[..n]);
        }

        let frame = &mut ws.frames[step.depth];
        let reach_slice = if step.cfg.is_hero_sweep {
            &frame.cur_hero_reach[..n]
        } else {
            &frame.cur_opp_reach[..n]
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
            if step.cfg.strat_w > 0.0 && r_w > 0.0 {
                let weight = step.cfg.strat_w * r_w;
                let s_row = &mut arena.strat_sums[base..base + legal_len];
                for (s_slot, &p) in s_row.iter_mut().zip(st.iter()) {
                    *s_slot += weight * p;
                }
            }
        }
    } else {
        ws.frames[step.depth].ret_ev[..n].fill(0.0);
        let has_fix = use_rnr && data.fix_offset != usize::MAX;
        for (k, &a) in data.legal.iter().enumerate().take(legal_len) {
            let act = a as usize;
            let mut branch_mass = 0.0f64;
            {
                let (cur_slice, next_slice) = ws.frames.split_at_mut(step.depth + 1);
                let cur = &cur_slice[step.depth];
                let next = &mut next_slice[0];
                if step.cfg.is_hero_sweep {
                    for i in 0..n {
                        let wf = cur.cur_opp_reach[i] * cur.node_strats[i][k];
                        next.cur_opp_reach[i] = wf;
                        branch_mass += wf;
                    }
                    if has_fix {
                        for i in 0..n {
                            let fp = arena.opp_fixed_strats[data.fix_offset + i * legal_len + k];
                            let wx = cur.cur_opp_fix_reach[i] * fp;
                            next.cur_opp_fix_reach[i] = wx;
                            branch_mass += wx;
                        }
                    }
                    if branch_mass > 1e-15 {
                        next.cur_hero_reach[..n].copy_from_slice(&cur.cur_hero_reach[..n]);
                    }
                } else {
                    for i in 0..n {
                        let w = cur.cur_hero_reach[i] * cur.node_strats[i][k];
                        next.cur_hero_reach[i] = w;
                        branch_mass += w;
                    }
                    if branch_mass > 1e-15 {
                        next.cur_opp_reach[..n].copy_from_slice(&cur.cur_opp_reach[..n]);
                    }
                }
            }
            if branch_mass > 1e-15 {
                visit_child(nodes, arena, ws, step.depth + 1, data.children[act]);
                let (cur_slice, next_slice) = ws.frames.split_at_mut(step.depth + 1);
                let cur = &mut cur_slice[step.depth];
                let next = &next_slice[0];
                for i in 0..n {
                    cur.ret_ev[i] += next.ret_ev[i];
                }
            }
        }
    }
}

/** Runs deterministic exact-combo PCFR+ sweeps with optional Safe Gadget or root-level RNR. */
pub(super) fn run_exact_combo_cfr_driver<N: ExactComboDecisionNode>(
    nodes: &mut [N],
    arena: &mut ExactComboArena,
    cfg: &ExactComboDriverCfg<'_>,
    mut traverse_root: impl FnMut(
        &mut [N],
        &mut ExactComboArena,
        &mut ExactComboWorkspace,
        ExactComboSweepCfg,
    ),
    mut eval_child: impl FnMut(&[N], &ExactComboArena, usize) -> f64,
) -> Option<ExactSolveResult> {
    if nodes.is_empty() {
        return None;
    }
    let n = cfg.hero_reach_init.len();
    if n == 0 || cfg.hero_idx >= n || cfg.opp_reach_init.len() != n {
        return None;
    }

    let (root_legal, root_legal_len, root_children, root_offset) = match nodes[0].decision() {
        Some(data) => (data.legal, data.legal_len, data.children, data.data_offset),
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
    let use_rnr = cfg.rnr_p > 1e-6;
    let gadget_active = cfg.use_safe_gadget && !use_rnr && n > 1 && burn_in > 0;
    let mut gadget_ready = false;
    let mut opp_alt_ev = vec![0.0f64; if gadget_active { n } else { 0 }];
    let mut gadget_regret = vec![[0.0f64; 2]; if gadget_active { n } else { 0 }];
    let mut gadget_pred = vec![[1.0f64, 0.0f64]; if gadget_active { n } else { 0 }];
    let mut gadget_follow_p = vec![1.0f64; if gadget_active { n } else { 0 }];
    let mut eff_opp_reach = cfg.opp_reach_init.to_vec();

    let mut ws = ExactComboWorkspace::new(n, 10);
    let check_early = cfg.num_iters >= 64;
    let check_start = (cfg.num_iters / 2).max(burn_in + 20);
    let min_deadline_iters = (burn_in + 16).min(cfg.num_iters);
    let mut prev_root = [0.0f64; HOLDEM_NUM_ACTIONS];
    let mut stable_checks = 0u8;

    for t in 0..cfg.num_iters {
        if gadget_active && gadget_ready {
            for i in 0..n {
                let p0 = gadget_pred[i][0].max(0.0);
                let p1 = gadget_pred[i][1].max(0.0);
                let p_follow = if p0 + p1 > 1e-12 { p0 / (p0 + p1) } else { 1.0 };
                gadget_follow_p[i] = p_follow;
                eff_opp_reach[i] = cfg.opp_reach_init[i]
                    * (MIN_GADGET_FOLLOW + (1.0 - MIN_GADGET_FOLLOW) * p_follow);
            }
        }

        let strat_w = if t >= burn_in {
            let k = (t - burn_in + 1) as f64;
            k * k
        } else {
            0.0
        };

        ws.frames[0].cur_hero_reach[..n].copy_from_slice(cfg.hero_reach_init);
        if use_rnr {
            let free_w = 1.0 - cfg.rnr_p;
            for i in 0..n {
                ws.frames[0].cur_opp_reach[i] = free_w * eff_opp_reach[i];
                ws.frames[0].cur_opp_fix_reach[i] = cfg.rnr_p * eff_opp_reach[i];
            }
        } else {
            ws.frames[0].cur_opp_reach[..n].copy_from_slice(&eff_opp_reach[..n]);
            ws.frames[0].cur_opp_fix_reach[..n].fill(0.0);
        }
        traverse_root(
            nodes,
            arena,
            &mut ws,
            ExactComboSweepCfg {
                player: cfg.my_player,
                is_hero_sweep: true,
                rnr_p: cfg.rnr_p,
                strat_w,
                icm_bf: cfg.icm_bf,
            },
        );

        ws.frames[0].cur_hero_reach[..n].copy_from_slice(cfg.hero_reach_init);
        ws.frames[0].cur_opp_reach[..n].copy_from_slice(&eff_opp_reach[..n]);
        ws.frames[0].cur_opp_fix_reach[..n].fill(0.0);
        traverse_root(
            nodes,
            arena,
            &mut ws,
            ExactComboSweepCfg {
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
                        for i in 0..n {
                            let cur_v = ws.frames[0].ret_ev[i];
                            let prior_v = prior_cfv.get(i).copied().unwrap_or(f64::NAN);
                            opp_alt_ev[i] = if prior_v.is_finite() {
                                0.60 * prior_v.clamp(lo, hi) + 0.40 * cur_v
                            } else {
                                cur_v
                            };
                        }
                    } else {
                        opp_alt_ev[..n].copy_from_slice(&ws.frames[0].ret_ev[..n]);
                    }
                    gadget_ready = true;
                }
            } else {
                for i in 0..n {
                    let v_follow = ws.frames[0].ret_ev[i];
                    let v_term = opp_alt_ev[i];
                    let pf = gadget_follow_p[i];
                    let g_ev = pf * v_follow + (1.0 - pf) * v_term;
                    let ir0 = v_follow - g_ev;
                    let ir1 = v_term - g_ev;
                    let r0 = (gadget_regret[i][0] + ir0).max(0.0);
                    let r1 = (gadget_regret[i][1] + ir1).max(0.0);
                    gadget_regret[i] = [r0, r1];
                    gadget_pred[i] = [(r0 + ir0).max(0.0), (r1 + ir1).max(0.0)];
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
        if check_early && done >= check_start && (done & 7) == 0 && done < cfg.num_iters {
            let hero_off = root_offset + cfg.hero_idx * root_legal_len;
            let cur_root = normalize_avg_dense(
                &arena.strat_sums[hero_off..hero_off + root_legal_len],
                &arena.regrets[hero_off..hero_off + root_legal_len],
                &root_legal[..root_legal_len],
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

    let hero_off = root_offset + cfg.hero_idx * root_legal_len;
    let root_strategy = normalize_avg_dense(
        &arena.strat_sums[hero_off..hero_off + root_legal_len],
        &arena.regrets[hero_off..hero_off + root_legal_len],
        &root_legal[..root_legal_len],
    );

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
