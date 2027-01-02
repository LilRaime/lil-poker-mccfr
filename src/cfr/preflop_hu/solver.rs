/*! Exact Deterministic Full-Tree Vectorized Heads-Up Preflop PCFR+ Solver. */

use std::time::Instant;

use rayon::prelude::*;

use super::{
    DEFAULT_PREFLOP_HU_STACKS, PFHU_CALL, PFHU_FOLD, PFHU_NUM_ACTIONS,
    game::{
        Compat169Table, HuLeafMatrices, PreflopHuTree, build_preflop_hu_tree, precompute_leaf_mats,
    },
    model::{PreflopHuModel, quantize_pfhu_probs},
};
use crate::{
    cfr::preflop_6max::Equity169Table,
    game::config::{BIG_BLIND_F64, NUM_PREFLOP_BUCKETS},
};

const MAX_HU_DEPTH: usize = 10;

/** Training hyperparameters for [`PreflopHuSolver`]. */
#[derive(Debug, Clone)]
pub struct PreflopHuTrainConfig {
    pub stacks_bb: Vec<u16>,
    pub iterations_per_stack: usize,
    pub threads: usize,
    pub eq_rollouts: usize,
    pub seed: u64,
}

impl Default for PreflopHuTrainConfig {
    fn default() -> Self {
        let threads = std::thread::available_parallelism()
            .map_or(4, std::num::NonZero::get)
            .min(16);
        Self {
            stacks_bb: DEFAULT_PREFLOP_HU_STACKS.to_vec(),
            iterations_per_stack: 2_000,
            threads,
            eq_rollouts: 10_000,
            seed: 42,
        }
    }
}

/** Per-stack exact convergence report produced during HU preflop PCFR+ training. */
#[derive(Debug, Clone, Copy)]
pub struct HuStackSolveReport {
    pub stack_bb: u16,
    pub nodes: usize,
    pub leaves: usize,
    pub infosets: usize,
    pub exploitability_mbb: f64,
    pub elapsed_secs: f64,
}

/** Exact deterministic vectorized PCFR+ solver producing a compact [`PreflopHuModel`]. */
pub struct PreflopHuSolver;

struct DepthFrame {
    reach0: [f32; NUM_PREFLOP_BUCKETS],
    reach1: [f32; NUM_PREFLOP_BUCKETS],
    ret_ev: [f32; NUM_PREFLOP_BUCKETS],
    child_evs: [[f32; NUM_PREFLOP_BUCKETS]; PFHU_NUM_ACTIONS],
    strats: [[f32; PFHU_NUM_ACTIONS]; NUM_PREFLOP_BUCKETS],
}

impl DepthFrame {
    #[inline]
    fn zeroed() -> Self {
        Self {
            reach0: [0.0; NUM_PREFLOP_BUCKETS],
            reach1: [0.0; NUM_PREFLOP_BUCKETS],
            ret_ev: [0.0; NUM_PREFLOP_BUCKETS],
            child_evs: [[0.0; NUM_PREFLOP_BUCKETS]; PFHU_NUM_ACTIONS],
            strats: [[0.0; PFHU_NUM_ACTIONS]; NUM_PREFLOP_BUCKETS],
        }
    }
}

struct SolverEnv<'a> {
    tree: &'a PreflopHuTree,
    compat: &'a Compat169Table,
    leaf_mats: &'a [HuLeafMatrices],
    regrets: &'a mut [[f64; PFHU_NUM_ACTIONS]],
    pred_regrets: &'a mut [[f64; PFHU_NUM_ACTIONS]],
    strat_sums: &'a mut [[f64; PFHU_NUM_ACTIONS]],
    frames: &'a mut [DepthFrame],
}

#[inline(always)]
fn regret_match_hu(pred: &[f64; PFHU_NUM_ACTIONS], n_act: usize) -> [f32; PFHU_NUM_ACTIONS] {
    let mut out = [0.0f32; PFHU_NUM_ACTIONS];
    let mut sum = 0.0f64;
    for a in 0..n_act {
        let p = pred[a].max(0.0);
        out[a] = p as f32;
        sum += p;
    }
    if sum > 1e-12 {
        let inv = (1.0 / sum) as f32;
        for v in &mut out[..n_act] {
            *v *= inv;
        }
    } else if n_act > 0 {
        let u = 1.0 / n_act as f32;
        for v in &mut out[..n_act] {
            *v = u;
        }
    }
    out
}

#[inline(always)]
fn fill_leaf_ev(
    frame: &mut DepthFrame,
    tree: &PreflopHuTree,
    compat: &Compat169Table,
    leaf_mats: &[HuLeafMatrices],
    leaf_idx: usize,
    traverser: usize,
) {
    let leaf = &tree.leaves[leaf_idx];
    let n = NUM_PREFLOP_BUCKETS;
    if leaf.fold_winner < 2 {
        let inv_bb = (1.0 / BIG_BLIND_F64) as f32;
        let pay = if usize::from(leaf.fold_winner) == traverser {
            (leaf.pot - leaf.contribs[traverser]) as f32 * inv_bb
        } else {
            -(leaf.contribs[traverser] as f32) * inv_bb
        };
        let opp_reach = if traverser == 0 {
            &frame.reach1
        } else {
            &frame.reach0
        };
        for h in 0..n {
            let row = &compat.deal_w[h];
            let mut mass = 0.0f32;
            for o in 0..n {
                mass += row[o] * opp_reach[o];
            }
            frame.ret_ev[h] = mass * pay;
        }
        return;
    }

    let lm = &leaf_mats[leaf_idx];
    if traverser == 0 {
        let opp_r = &frame.reach1;
        for h0 in 0..n {
            let row = &lm.p0_pay_mat[h0 * n..(h0 + 1) * n];
            let mut acc = 0.0f32;
            for h1 in 0..n {
                acc += row[h1] * opp_r[h1];
            }
            frame.ret_ev[h0] = acc;
        }
    } else {
        let opp_r = &frame.reach0;
        for h1 in 0..n {
            let row = &lm.p0_pay_mat_t[h1 * n..(h1 + 1) * n];
            let mut acc = 0.0f32;
            for h0 in 0..n {
                acc += row[h0] * opp_r[h0];
            }
            frame.ret_ev[h1] = -acc;
        }
    }
}

fn traverse_hu_cfr(
    env: &mut SolverEnv<'_>,
    depth: usize,
    node_ptr: i32,
    traverser: usize,
    strat_w: f64,
) {
    if node_ptr < 0 {
        let leaf_idx = (-(node_ptr + 1)) as usize;
        fill_leaf_ev(
            &mut env.frames[depth],
            env.tree,
            env.compat,
            env.leaf_mats,
            leaf_idx,
            traverser,
        );
        return;
    }

    let n_idx = node_ptr as usize;
    let node = env.tree.nodes[n_idx];
    let player = usize::from(node.player);
    let n_act = usize::from(node.num_actions);
    let base_i = n_idx * NUM_PREFLOP_BUCKETS;
    let n = NUM_PREFLOP_BUCKETS;

    {
        let frame = &mut env.frames[depth];
        for h in 0..n {
            frame.strats[h] = regret_match_hu(&env.pred_regrets[base_i + h], n_act);
        }
    }

    if player == traverser {
        for a in 0..n_act {
            {
                let (cur_s, nxt_s) = env.frames.split_at_mut(depth + 1);
                let cur = &cur_s[depth];
                let nxt = &mut nxt_s[0];
                if traverser == 0 {
                    for h in 0..n {
                        nxt.reach0[h] = cur.reach0[h] * cur.strats[h][a];
                    }
                    nxt.reach1 = cur.reach1;
                } else {
                    for h in 0..n {
                        nxt.reach1[h] = cur.reach1[h] * cur.strats[h][a];
                    }
                    nxt.reach0 = cur.reach0;
                }
            }
            traverse_hu_cfr(env, depth + 1, node.children[a], traverser, strat_w);
            let (cur_s, nxt_s) = env.frames.split_at_mut(depth + 1);
            cur_s[depth].child_evs[a] = nxt_s[0].ret_ev;
        }

        let frame = &mut env.frames[depth];
        for h in 0..n {
            let st = &frame.strats[h];
            let mut node_ev = 0.0f64;
            for a in 0..n_act {
                node_ev += f64::from(st[a]) * f64::from(frame.child_evs[a][h]);
            }
            frame.ret_ev[h] = node_ev as f32;

            let r_row = &mut env.regrets[base_i + h];
            let p_row = &mut env.pred_regrets[base_i + h];
            for a in 0..n_act {
                let inst = f64::from(frame.child_evs[a][h]) - node_ev;
                let next_r = (r_row[a] + inst).max(0.0);
                r_row[a] = next_r;
                p_row[a] = (next_r + inst).max(0.0);
            }

            if strat_w > 0.0 {
                let my_r = if traverser == 0 {
                    frame.reach0[h]
                } else {
                    frame.reach1[h]
                };
                if my_r > 0.0 {
                    let w = strat_w * f64::from(my_r);
                    let s_row = &mut env.strat_sums[base_i + h];
                    for a in 0..n_act {
                        s_row[a] += w * f64::from(st[a]);
                    }
                }
            }
        }
    } else {
        env.frames[depth].ret_ev = [0.0; NUM_PREFLOP_BUCKETS];
        for a in 0..n_act {
            let mut mass = 0.0f32;
            {
                let (cur_s, nxt_s) = env.frames.split_at_mut(depth + 1);
                let cur = &cur_s[depth];
                let nxt = &mut nxt_s[0];
                if traverser == 0 {
                    for h in 0..n {
                        let w = cur.reach1[h] * cur.strats[h][a];
                        nxt.reach1[h] = w;
                        mass += w;
                    }
                    if mass > 1e-18 {
                        nxt.reach0 = cur.reach0;
                    }
                } else {
                    for h in 0..n {
                        let w = cur.reach0[h] * cur.strats[h][a];
                        nxt.reach0[h] = w;
                        mass += w;
                    }
                    if mass > 1e-18 {
                        nxt.reach1 = cur.reach1;
                    }
                }
            }
            if mass > 1e-18 {
                traverse_hu_cfr(env, depth + 1, node.children[a], traverser, strat_w);
                let (cur_s, nxt_s) = env.frames.split_at_mut(depth + 1);
                let cur = &mut cur_s[depth];
                let nxt = &nxt_s[0];
                for h in 0..n {
                    cur.ret_ev[h] += nxt.ret_ev[h];
                }
            }
        }
    }
}

fn extract_dense_strategy(
    strat_row: &[f64; PFHU_NUM_ACTIONS],
    regret_row: &[f64; PFHU_NUM_ACTIONS],
    actions: [u8; PFHU_NUM_ACTIONS],
    num_actions: usize,
) -> [f64; PFHU_NUM_ACTIONS] {
    let mut dense = [0.0f64; PFHU_NUM_ACTIONS];
    let strat_sum: f64 = strat_row[..num_actions].iter().sum();
    if strat_sum > 1e-12 {
        let inv = 1.0 / strat_sum;
        for a in 0..num_actions {
            dense[actions[a] as usize] += strat_row[a] * inv;
        }
        return dense;
    }

    let reg_pos: f64 = regret_row[..num_actions].iter().map(|&r| r.max(0.0)).sum();
    if reg_pos > 1e-9 {
        let inv = 1.0 / reg_pos;
        for a in 0..num_actions {
            dense[actions[a] as usize] += regret_row[a].max(0.0) * inv;
        }
        return dense;
    }

    if actions[..num_actions].contains(&PFHU_FOLD) {
        dense[PFHU_FOLD as usize] = 1.0;
    } else if actions[..num_actions].contains(&PFHU_CALL) {
        dense[PFHU_CALL as usize] = 1.0;
    } else if let Some(&first) = actions[..num_actions].first() {
        dense[first as usize] = 1.0;
    }
    dense
}

struct BrCtx<'a> {
    tree: &'a PreflopHuTree,
    compat: &'a Compat169Table,
    leaf_mats: &'a [HuLeafMatrices],
    avg_strats: &'a [[f32; PFHU_NUM_ACTIONS]],
    br_player: usize,
}

fn best_response_rec(
    ctx: &BrCtx<'_>,
    node_ptr: i32,
    opp_reach: &[f32; NUM_PREFLOP_BUCKETS],
    out_ev: &mut [f32; NUM_PREFLOP_BUCKETS],
) {
    let n = NUM_PREFLOP_BUCKETS;
    if node_ptr < 0 {
        let leaf_idx = (-(node_ptr + 1)) as usize;
        let leaf = &ctx.tree.leaves[leaf_idx];
        if leaf.fold_winner < 2 {
            let inv_bb = (1.0 / BIG_BLIND_F64) as f32;
            let pay = if usize::from(leaf.fold_winner) == ctx.br_player {
                (leaf.pot - leaf.contribs[ctx.br_player]) as f32 * inv_bb
            } else {
                -(leaf.contribs[ctx.br_player] as f32) * inv_bb
            };
            for h in 0..n {
                let row = &ctx.compat.deal_w[h];
                let mut mass = 0.0f32;
                for o in 0..n {
                    mass += row[o] * opp_reach[o];
                }
                out_ev[h] = mass * pay;
            }
            return;
        }
        let lm = &ctx.leaf_mats[leaf_idx];
        if ctx.br_player == 0 {
            for h0 in 0..n {
                let row = &lm.p0_pay_mat[h0 * n..(h0 + 1) * n];
                let mut acc = 0.0f32;
                for h1 in 0..n {
                    acc += row[h1] * opp_reach[h1];
                }
                out_ev[h0] = acc;
            }
        } else {
            for h1 in 0..n {
                let row = &lm.p0_pay_mat_t[h1 * n..(h1 + 1) * n];
                let mut acc = 0.0f32;
                for h0 in 0..n {
                    acc += row[h0] * opp_reach[h0];
                }
                out_ev[h1] = -acc;
            }
        }
        return;
    }

    let n_idx = node_ptr as usize;
    let node = &ctx.tree.nodes[n_idx];
    let n_act = usize::from(node.num_actions);
    let base_i = n_idx * n;

    if usize::from(node.player) == ctx.br_player {
        let mut child_ev = [0.0f32; NUM_PREFLOP_BUCKETS];
        out_ev.fill(f32::NEG_INFINITY);
        for &child in node.children.iter().take(n_act) {
            best_response_rec(ctx, child, opp_reach, &mut child_ev);
            for h in 0..n {
                if child_ev[h] > out_ev[h] {
                    out_ev[h] = child_ev[h];
                }
            }
        }
    } else {
        out_ev.fill(0.0);
        let mut next_opp = [0.0f32; NUM_PREFLOP_BUCKETS];
        let mut child_ev = [0.0f32; NUM_PREFLOP_BUCKETS];
        for (a, &child) in node.children.iter().enumerate().take(n_act) {
            let mut mass = 0.0f32;
            for h in 0..n {
                let w = opp_reach[h] * ctx.avg_strats[base_i + h][a];
                next_opp[h] = w;
                mass += w;
            }
            if mass <= 1e-18 {
                continue;
            }
            best_response_rec(ctx, child, &next_opp, &mut child_ev);
            for h in 0..n {
                out_ev[h] += child_ev[h];
            }
        }
    }
}

fn compute_exact_nash_conv_mbb(
    tree: &PreflopHuTree,
    compat: &Compat169Table,
    leaf_mats: &[HuLeafMatrices],
    avg_strats: &[[f32; PFHU_NUM_ACTIONS]],
) -> f64 {
    let init_opp = [1.0f32; NUM_PREFLOP_BUCKETS];
    let mut br0 = [0.0f32; NUM_PREFLOP_BUCKETS];
    let mut br1 = [0.0f32; NUM_PREFLOP_BUCKETS];
    let ctx0 = BrCtx {
        tree,
        compat,
        leaf_mats,
        avg_strats,
        br_player: 0,
    };
    let ctx1 = BrCtx {
        tree,
        compat,
        leaf_mats,
        avg_strats,
        br_player: 1,
    };
    best_response_rec(&ctx0, 0, &init_opp, &mut br0);
    best_response_rec(&ctx1, 0, &init_opp, &mut br1);
    let br0_total: f64 = br0.iter().map(|&v| f64::from(v)).sum();
    let br1_total: f64 = br1.iter().map(|&v| f64::from(v)).sum();
    ((br0_total + br1_total) * 0.5).max(0.0) * 1000.0
}

type SolvedHuStack = (HuStackSolveReport, Vec<(u64, [u16; PFHU_NUM_ACTIONS])>);

fn train_single_stack(
    stack_bb: u16,
    iterations: usize,
    eq_table: &Equity169Table,
    compat: &Compat169Table,
) -> SolvedHuStack {
    let start = Instant::now();
    let tree = build_preflop_hu_tree(stack_bb);
    let leaf_mats = precompute_leaf_mats(&tree, eq_table, compat);
    let total_infosets = tree.nodes.len() * NUM_PREFLOP_BUCKETS;

    let mut regrets = vec![[0.0f64; PFHU_NUM_ACTIONS]; total_infosets];
    let mut pred_regrets = vec![[0.0f64; PFHU_NUM_ACTIONS]; total_infosets];
    let mut strat_sums = vec![[0.0f64; PFHU_NUM_ACTIONS]; total_infosets];
    let mut frames: Vec<DepthFrame> = (0..MAX_HU_DEPTH).map(|_| DepthFrame::zeroed()).collect();

    let num_iters = iterations.max(1);
    let burn_in = num_iters / 4;

    for t in 0..num_iters {
        let strat_w = if t >= burn_in {
            let k = (t - burn_in + 1) as f64;
            k * k
        } else {
            0.0
        };
        for traverser in 0..2 {
            frames[0].reach0 = [1.0f32; NUM_PREFLOP_BUCKETS];
            frames[0].reach1 = [1.0f32; NUM_PREFLOP_BUCKETS];
            let mut env = SolverEnv {
                tree: &tree,
                compat,
                leaf_mats: &leaf_mats,
                regrets: &mut regrets,
                pred_regrets: &mut pred_regrets,
                strat_sums: &mut strat_sums,
                frames: &mut frames,
            };
            traverse_hu_cfr(&mut env, 0, 0, traverser, strat_w);
        }
    }

    let mut avg_strats = vec![[0.0f32; PFHU_NUM_ACTIONS]; total_infosets];
    let mut entries = Vec::with_capacity(total_infosets);
    for (n_idx, node) in tree.nodes.iter().enumerate() {
        let n_act = usize::from(node.num_actions);
        let base_i = n_idx * NUM_PREFLOP_BUCKETS;
        for h in 0..NUM_PREFLOP_BUCKETS {
            let idx = base_i + h;
            let dense =
                extract_dense_strategy(&strat_sums[idx], &regrets[idx], node.actions, n_act);
            for a in 0..n_act {
                avg_strats[idx][a] = dense[node.actions[a] as usize] as f32;
            }
            let hash = super::PreflopHuLine::hash_with_hand(node.hash_base, h);
            entries.push((hash, quantize_pfhu_probs(&dense)));
        }
    }

    let exploitability_mbb = compute_exact_nash_conv_mbb(&tree, compat, &leaf_mats, &avg_strats);
    let report = HuStackSolveReport {
        stack_bb,
        nodes: tree.nodes.len(),
        leaves: tree.leaves.len(),
        infosets: total_infosets,
        exploitability_mbb,
        elapsed_secs: start.elapsed().as_secs_f64(),
    };
    (report, entries)
}

impl PreflopHuSolver {
    /** Solves all configured stack depths in parallel via exact vectorized PCFR+. */
    pub fn train(cfg: &PreflopHuTrainConfig) -> (PreflopHuModel, Vec<HuStackSolveReport>) {
        let mut stacks = cfg.stacks_bb.clone();
        stacks.sort_unstable();
        stacks.dedup();
        if stacks.is_empty() {
            return (PreflopHuModel::empty(), Vec::new());
        }

        let eq_table = Equity169Table::precompute(cfg.eq_rollouts, cfg.seed);
        let compat = Compat169Table::precompute();

        let solve_all = || {
            stacks
                .par_iter()
                .map(|&s| train_single_stack(s, cfg.iterations_per_stack, &eq_table, &compat))
                .collect::<Vec<_>>()
        };

        let results = if let Ok(pool) = rayon::ThreadPoolBuilder::new()
            .num_threads(cfg.threads.max(1))
            .build()
        {
            pool.install(solve_all)
        } else {
            solve_all()
        };

        let mut reports = Vec::with_capacity(results.len());
        let mut all_entries = Vec::new();
        for (rep, mut stack_entries) in results {
            reports.push(rep);
            all_entries.append(&mut stack_entries);
        }
        all_entries.sort_unstable_by_key(|&(h, _)| h);
        all_entries.dedup_by_key(|(h, _)| *h);

        (
            PreflopHuModel::from_sorted_entries(stacks, all_entries),
            reports,
        )
    }
}
