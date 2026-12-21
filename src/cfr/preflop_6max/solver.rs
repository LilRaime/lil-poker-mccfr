/*! Parallel Chunk-Synchronized External-Sampling DCFR+ Solver for 6-Max Preflop. */

use std::time::Instant;

use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;

use super::equity::Equity169Table;
use super::game::{Preflop6MaxTree, build_preflop_6max_tree, evaluate_leaf_payoff};
use super::model::{Preflop6MaxModel, quantize_pf6_probs};
use super::{
    DEFAULT_PREFLOP_6MAX_STACKS, PF6_CALL, PF6_FOLD, PF6_NUM_ACTIONS, PF6_NUM_SEATS,
    Preflop6MaxLine,
};
use crate::{
    cfr::abstraction::preflop_bucket,
    game::{
        config::NUM_PREFLOP_BUCKETS,
        holdem::{ALL_52_CARDS, Card},
    },
};

const REDUCE_CHUNK_SIZE: usize = 4_096;

/** Training hyperparameters for [`Preflop6MaxSolver`]. */
#[derive(Debug, Clone)]
pub struct Preflop6MaxTrainConfig {
    pub stacks_bb: Vec<u16>,
    pub iterations_per_stack: u64,
    pub threads: usize,
    pub eq_rollouts: usize,
    pub seed: u64,
    pub strategy_delay: f64,
}

impl Default for Preflop6MaxTrainConfig {
    fn default() -> Self {
        let threads = std::thread::available_parallelism()
            .map_or(4, std::num::NonZero::get)
            .min(32);
        Self {
            stacks_bb: DEFAULT_PREFLOP_6MAX_STACKS.to_vec(),
            iterations_per_stack: 5_000_000,
            threads,
            eq_rollouts: 4_000,
            seed: 42,
            strategy_delay: 0.20,
        }
    }
}

/** Standalone parallel DCFR+ solver producing a compact [`Preflop6MaxModel`]. */
pub struct Preflop6MaxSolver;

#[inline]
fn regret_match(regrets: &[f32; PF6_NUM_ACTIONS], num_actions: usize) -> [f32; PF6_NUM_ACTIONS] {
    let mut sigma = [0.0f32; PF6_NUM_ACTIONS];
    let mut pos_sum = 0.0f32;
    for a in 0..num_actions {
        let r = regrets[a].max(0.0);
        sigma[a] = r;
        pos_sum += r;
    }
    if pos_sum > 1e-8 {
        let inv = 1.0 / pos_sum;
        for s in &mut sigma[..num_actions] {
            *s *= inv;
        }
    } else {
        let inv = 1.0 / num_actions.max(1) as f32;
        for s in &mut sigma[..num_actions] {
            *s = inv;
        }
    }
    sigma
}

#[inline]
fn sample_action_idx(
    sigma: &[f32; PF6_NUM_ACTIONS],
    num_actions: usize,
    rng: &mut SmallRng,
) -> usize {
    let mut roll: f32 = rng.random();
    for (a, &p) in sigma[..num_actions].iter().enumerate() {
        roll -= p;
        if roll <= 0.0 {
            return a;
        }
    }
    num_actions.saturating_sub(1)
}

struct TraverseEnv<'a> {
    tree: &'a Preflop6MaxTree,
    regrets: &'a [[f32; PF6_NUM_ACTIONS]],
    local_regrets: &'a mut [[f32; PF6_NUM_ACTIONS]],
    local_strats: &'a mut [[f64; PF6_NUM_ACTIONS]],
    eq_table: &'a Equity169Table,
    holes: &'a [[Card; 2]; PF6_NUM_SEATS],
    hand_ids: &'a [u8; PF6_NUM_SEATS],
    deck_rem: &'a [Card],
    traverser: usize,
    iter_weight: f64,
    rng: &'a mut SmallRng,
}

fn traverse_node(
    env: &mut TraverseEnv<'_>,
    node_idx: i32,
    my_reach: f64,
    board_opt: &mut Option<[Card; 5]>,
) -> f32 {
    if node_idx < 0 {
        let leaf_idx = (-(node_idx + 1)) as usize;
        return evaluate_leaf_payoff(
            &env.tree.leaves[leaf_idx],
            env.traverser,
            env.hand_ids,
            env.holes,
            board_opt,
            env.eq_table,
            env.deck_rem,
        );
    }

    let n_idx = node_idx as usize;
    let node = &env.tree.nodes[n_idx];
    let seat = node.seat as usize;
    let num_actions = node.num_actions as usize;
    let infoset_idx = n_idx * NUM_PREFLOP_BUCKETS + env.hand_ids[seat] as usize;
    let sigma = regret_match(&env.regrets[infoset_idx], num_actions);

    if seat == env.traverser {
        if env.iter_weight > 0.0 && my_reach > 0.0 {
            let acc_w = env.iter_weight * my_reach;
            let s_row = &mut env.local_strats[infoset_idx];
            for a in 0..num_actions {
                s_row[a] += acc_w * f64::from(sigma[a]);
            }
        }
        let mut child_evs = [0.0f32; PF6_NUM_ACTIONS];
        let mut node_ev = 0.0f32;
        for a in 0..num_actions {
            let next_reach = my_reach * f64::from(sigma[a]);
            let ev = traverse_node(env, node.children[a], next_reach, board_opt);
            child_evs[a] = ev;
            node_ev += sigma[a] * ev;
        }
        let r_row = &mut env.local_regrets[infoset_idx];
        for a in 0..num_actions {
            r_row[a] += child_evs[a] - node_ev;
        }
        node_ev
    } else {
        let sampled = sample_action_idx(&sigma, num_actions, env.rng);
        traverse_node(env, node.children[sampled], my_reach, board_opt)
    }
}

fn deal_17_cards(deck: &mut [Card; 52], rng: &mut SmallRng) {
    for k in 0..17 {
        let j = k + rng.random_range(0..(52 - k));
        deck.swap(k, j);
    }
}

type WorkerDeltaBuf = (Vec<[f32; PF6_NUM_ACTIONS]>, Vec<[f64; PF6_NUM_ACTIONS]>);

struct ChunkJob<'a> {
    tree: &'a Preflop6MaxTree,
    regrets: &'a [[f32; PF6_NUM_ACTIONS]],
    eq_table: &'a Equity169Table,
    deals: u64,
    iter_weight: f64,
    seed: u64,
}

fn run_worker_chunk(
    job: &ChunkJob<'_>,
    local_regrets: &mut [[f32; PF6_NUM_ACTIONS]],
    local_strats: &mut [[f64; PF6_NUM_ACTIONS]],
) {
    local_regrets.fill([0.0f32; PF6_NUM_ACTIONS]);
    local_strats.fill([0.0f64; PF6_NUM_ACTIONS]);
    let mut rng = SmallRng::seed_from_u64(job.seed);
    let mut deck = ALL_52_CARDS;
    let mut holes = [[ALL_52_CARDS[0]; 2]; PF6_NUM_SEATS];
    let mut hand_ids = [0u8; PF6_NUM_SEATS];

    for _ in 0..job.deals {
        deal_17_cards(&mut deck, &mut rng);
        for s in 0..PF6_NUM_SEATS {
            let c0 = deck[s * 2];
            let c1 = deck[s * 2 + 1];
            holes[s] = [c0, c1];
            hand_ids[s] = preflop_bucket(c0, c1).0 as u8;
        }
        let deck_rem = &deck[12..17];
        let mut board_opt = None;
        for traverser in 0..PF6_NUM_SEATS {
            let mut env = TraverseEnv {
                tree: job.tree,
                regrets: job.regrets,
                local_regrets,
                local_strats,
                eq_table: job.eq_table,
                holes: &holes,
                hand_ids: &hand_ids,
                deck_rem,
                traverser,
                iter_weight: job.iter_weight,
                rng: &mut rng,
            };
            let _ = traverse_node(&mut env, 0, 1.0, &mut board_opt);
        }
    }
}

fn format_duration(secs: f64) -> String {
    let s = secs.max(0.0).round() as u64;
    if s >= 3600 {
        format!("{}h{:02}m", s / 3600, (s % 3600) / 60)
    } else if s >= 60 {
        format!("{}m{:02}s", s / 60, s % 60)
    } else {
        format!("{s}s")
    }
}

fn extract_node_strategy(
    strat_row: &[f64; PF6_NUM_ACTIONS],
    regret_row: &[f32; PF6_NUM_ACTIONS],
    actions: [u8; PF6_NUM_ACTIONS],
    num_actions: usize,
) -> [f64; PF6_NUM_ACTIONS] {
    let mut dense = [0.0f64; PF6_NUM_ACTIONS];
    let strat_sum: f64 = strat_row[..num_actions].iter().sum();
    if strat_sum > 1e-9 {
        let inv = 1.0 / strat_sum;
        for a in 0..num_actions {
            let code = actions[a] as usize;
            dense[code] += strat_row[a] * inv;
        }
        return dense;
    }

    let reg_pos: f32 = regret_row[..num_actions].iter().map(|&r| r.max(0.0)).sum();
    if reg_pos > 1e-6 {
        let inv = 1.0 / f64::from(reg_pos);
        for a in 0..num_actions {
            let code = actions[a] as usize;
            dense[code] += f64::from(regret_row[a].max(0.0)) * inv;
        }
        return dense;
    }

    /* Safe fallback for unreachable off-equilibrium nodes. */
    if actions[..num_actions].contains(&PF6_FOLD) {
        dense[PF6_FOLD as usize] = 1.0;
    } else if actions[..num_actions].contains(&PF6_CALL) {
        dense[PF6_CALL as usize] = 1.0;
    } else if let Some(&first) = actions[..num_actions].first() {
        dense[first as usize] = 1.0;
    }
    dense
}

fn train_single_stack(
    stack_bb: u16,
    cfg: &Preflop6MaxTrainConfig,
    eq_table: &Equity169Table,
) -> Vec<(u64, [u16; PF6_NUM_ACTIONS])> {
    let tree = build_preflop_6max_tree(stack_bb);
    let total_infosets = tree.nodes.len() * NUM_PREFLOP_BUCKETS;
    println!(
        "  [Stack {:>3} BB] tree={} nodes, {} leaves, {} infosets",
        stack_bb,
        tree.nodes.len(),
        tree.leaves.len(),
        total_infosets
    );

    let mut regrets = vec![[0.0f32; PF6_NUM_ACTIONS]; total_infosets];
    let mut strat_sums = vec![[0.0f64; PF6_NUM_ACTIONS]; total_infosets];

    let target_deals = cfg.iterations_per_stack.max(1);
    let workers = cfg.threads.max(1);
    let delay_deals = ((target_deals as f64) * cfg.strategy_delay.clamp(0.0, 0.5)) as u64;
    let target_chunks = (target_deals / 2_048).clamp(80, 2_500);
    let max_batch = (target_deals / target_chunks).max((workers as u64).saturating_mul(64));
    let mut worker_bufs: Vec<WorkerDeltaBuf> = (0..workers)
        .map(|_| {
            (
                vec![[0.0f32; PF6_NUM_ACTIONS]; total_infosets],
                vec![[0.0f64; PF6_NUM_ACTIONS]; total_infosets],
            )
        })
        .collect();
    let log_step = (target_deals / 10).max(1);
    let mut next_log = log_step;
    let mut done_deals = 0u64;
    let mut chunk_idx = 0u64;
    let start = Instant::now();

    while done_deals < target_deals {
        let remaining = target_deals - done_deals;
        let batch_deals = remaining.min(max_batch);
        let active_workers = workers.min(batch_deals as usize).max(1);
        let base_share = batch_deals / active_workers as u64;
        let extra = batch_deals % active_workers as u64;

        let t_epoch = (chunk_idx + 1) as f64;
        /* Skip Chunk 0 (uniform regrets) and early warmup before accumulating strategy sums. */
        let iter_weight = if chunk_idx > 0 && done_deals >= delay_deals {
            (t_epoch / (t_epoch + 1.0)).powi(2) * t_epoch
        } else {
            0.0
        };

        {
            let regrets_ref = &regrets;
            let active_bufs = &mut worker_bufs[..active_workers];
            active_bufs
                .par_iter_mut()
                .enumerate()
                .for_each(|(w, (lr, ls))| {
                    let deals = base_share + u64::from((w as u64) < extra);
                    let worker_seed = cfg
                        .seed
                        .wrapping_add(u64::from(stack_bb).wrapping_mul(0x517C_C1B7_2722_0A95))
                        .wrapping_add(chunk_idx.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        .wrapping_add(w as u64);
                    let job = ChunkJob {
                        tree: &tree,
                        regrets: regrets_ref,
                        eq_table,
                        deals,
                        iter_weight,
                        seed: worker_seed,
                    };
                    run_worker_chunk(&job, lr, ls);
                });
        }

        let pos_discount = (t_epoch.powf(1.5) / (t_epoch.powf(1.5) + 1.0)) as f32;
        let active_bufs_ref = &worker_bufs[..active_workers];
        regrets
            .par_chunks_mut(REDUCE_CHUNK_SIZE)
            .zip(strat_sums.par_chunks_mut(REDUCE_CHUNK_SIZE))
            .enumerate()
            .for_each(|(c_idx, (r_chunk, s_chunk))| {
                let base_i = c_idx * REDUCE_CHUNK_SIZE;
                for (offset, (r_row, s_row)) in
                    r_chunk.iter_mut().zip(s_chunk.iter_mut()).enumerate()
                {
                    let i = base_i + offset;
                    let mut sum_r = [0.0f32; PF6_NUM_ACTIONS];
                    let mut sum_s = [0.0f64; PF6_NUM_ACTIONS];
                    for (lr, ls) in active_bufs_ref {
                        let lrr = lr[i];
                        let lss = ls[i];
                        for a in 0..PF6_NUM_ACTIONS {
                            sum_r[a] += lrr[a];
                            sum_s[a] += lss[a];
                        }
                    }
                    /* Apply DCFR+ discount and zero-floor ONCE per epoch across summed deltas. */
                    for a in 0..PF6_NUM_ACTIONS {
                        r_row[a] = (r_row[a] * pos_discount + sum_r[a]).max(0.0);
                        s_row[a] += sum_s[a];
                    }
                }
            });

        done_deals += batch_deals;
        chunk_idx += 1;

        if done_deals >= next_log || done_deals >= target_deals {
            let elapsed = start.elapsed().as_secs_f64();
            let speed_k = if elapsed > 1e-6 {
                done_deals as f64 / elapsed / 1_000.0
            } else {
                0.0
            };
            let eta = if done_deals > 0 && done_deals < target_deals {
                elapsed * ((target_deals - done_deals) as f64 / done_deals as f64)
            } else {
                0.0
            };
            println!(
                "    [{:>10}/{:>10} | {:>5.1}%]  speed={:.1}k deals/s  elapsed={}  eta={}",
                done_deals,
                target_deals,
                100.0 * done_deals as f64 / target_deals as f64,
                speed_k,
                format_duration(elapsed),
                format_duration(eta),
            );
            while next_log <= done_deals {
                next_log += log_step;
            }
        }
    }

    let mut entries = Vec::with_capacity(total_infosets);
    for (n_idx, node) in tree.nodes.iter().enumerate() {
        let base_h = node.hash_base;
        let num_actions = node.num_actions as usize;
        for hand in 0..NUM_PREFLOP_BUCKETS {
            let idx = n_idx * NUM_PREFLOP_BUCKETS + hand;
            let probs =
                extract_node_strategy(&strat_sums[idx], &regrets[idx], node.actions, num_actions);
            let h = Preflop6MaxLine::hash_with_hand(base_h, hand);
            entries.push((h, quantize_pf6_probs(&probs)));
        }
    }
    entries
}

impl Preflop6MaxSolver {
    /** Trains a full multi-stack 6-max preflop equilibrium model using parallel DCFR+. */
    pub fn train(cfg: &Preflop6MaxTrainConfig) -> Preflop6MaxModel {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(cfg.threads.max(1))
            .build();
        let train_body = || {
            let eq_start = Instant::now();
            println!(
                "Precomputing 169×169 canonical equity matrix ({} rollouts/pair)...",
                cfg.eq_rollouts
            );
            let eq_table = Equity169Table::precompute(cfg.eq_rollouts, cfg.seed);
            println!(
                "Equity matrix ready in {:.2}s",
                eq_start.elapsed().as_secs_f64()
            );

            let mut all_entries = Vec::new();
            let mut stacks_sorted = cfg.stacks_bb.clone();
            stacks_sorted.sort_unstable();
            stacks_sorted.dedup();

            for &stack_bb in &stacks_sorted {
                let mut stack_entries = train_single_stack(stack_bb, cfg, &eq_table);
                all_entries.append(&mut stack_entries);
            }

            all_entries.sort_unstable_by_key(|&(h, _)| h);
            all_entries.dedup_by_key(|e| e.0);
            Preflop6MaxModel::from_sorted_entries(stacks_sorted, all_entries)
        };

        if let Ok(p) = pool {
            p.install(train_body)
        } else {
            train_body()
        }
    }
}
